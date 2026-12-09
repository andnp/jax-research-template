"""H₂S scrubber benchmark: multi-loop supervisory control of a chemical scrubber.

Models a caustic/bleach scrubber for removing H₂S from a gas stream.
The RL agent controls setpoints for three dosing loops; plant-side PI
controllers chase those setpoints with realistic imperfections.

Action space (3D):
  action[0]: pH setpoint for caustic dosing loop
  action[1]: ORP setpoint for bleach dosing loop (mV)
  action[2]: softened-water makeup flow setpoint (L/min)

Observation space (12D):
  [0]  sensed pH           (from caustic loop sensor)
  [1]  sensed ORP          (from bleach loop sensor, mV)
  [2]  sump level           (m³)
  [3]  inlet H₂S           (ppmv, direct measurement)
  [4]  outlet H₂S          (ppmv, direct measurement)
  [5]  gas flow             (m³/h, direct measurement)
  [6]  removal efficiency   (0–1)
  [7]  caustic pump speed   (rpm)
  [8]  bleach pump speed    (rpm)
  [9]  measured makeup flow (L/min)
  [10] sump temperature     (°C)
  [11] step fraction of day (0–1, diurnal context)

Reward: minimize OPEX subject to compliance, meaning outlet H₂S < outlet_h2s_limit_ppm
or removal efficiency ≥ target_efficiency. The penalty hinges on the effective target
min(target_efficiency, 1 - limit/inlet), which encodes that OR.
  reward = -efficiency_penalty - cost_weight × OPEX_rate × dt
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from math import inf, isclose, isfinite, pi
from types import MappingProxyType

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.actuators.dosing_system import DosingSystemParams, DosingSystemState
from process_control.actuators.dosing_system import actuate as dosing_actuate
from process_control.actuators.dosing_system import reset as dosing_reset
from process_control.actuators.dosing_system import sense as dosing_sense
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, Drive, initial_state, latch_open_actions, step_controls
from process_control.control_slots.loop import Loop, PIControllerAdapter
from process_control.control_slots.sources import Fixed, Open, collect_open_sources
from process_control.controllers.hysteresis import hysteresis_state
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, track_output
from process_control.fields import Phase
from process_control.integration_records import AdvanceStatus, unless_failed
from process_control.inventory import HoldupState
from process_control.lag_chain import advance_lag_chain
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.gas_source import (
    GasSourceParams,
    GasSourceState,
    GasSourceTrajectory,
    trajectory_step,
)
from process_control.scenarios.gas_source import reset as gas_reset
from process_control.scenarios.gas_source import step as gas_step
from process_control.scheduling import held_sample
from process_control.sensors.analyzer_range import AnalyzerRange
from process_control.sensors.redundant import SensorSelection, select_redundant_measurement
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step
from process_control.streams import Stream
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemandParams
from process_control.units.h2s_scrubber.column import process_column
from process_control.units.h2s_scrubber.contactor import (
    ContactorParams,
    GasInlet,
)
from process_control.units.h2s_scrubber.hypochlorite_decay import HypochloriteDecayParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.orp import liquor_readings
from process_control.units.h2s_scrubber.stocks import caustic_stock, hypochlorite_stock
from process_control.units.h2s_scrubber.sump import (
    absorbed_gas_load,
    advance_sump,
    heat_balance,
    initial_sump,
    makeup_and_evaporation_streams,
    sump_concentrations,
    sump_params,
)
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidationParams
from process_control.units.holdup import HoldupParams
from process_control.units.hydraulics import LevelGeometry, PrismaticGeometry

# ── Configuration ─────────────────────────────────────────────────────


class H2SScenario(StrEnum):
    NOMINAL = "nominal"
    LOAD_SHIFT = "load_shift"


@dataclass(frozen=True, slots=True)
class H2SScenarioContract:
    """Immutable construction-time contract for a named H₂S evaluation regime."""

    name: H2SScenario
    load_shift_step: int | None
    load_shift_multiplier: float


@dataclass(frozen=True, slots=True)
class H2SObjectiveProfile:
    """A named removal target, outlet limit, and objective provenance."""

    name: str
    target_efficiency: float
    outlet_h2s_limit_ppm: float
    efficiency_penalty_weight: float
    source: str


ARC0879C_OBJECTIVE = H2SObjectiveProfile(
    "arc0879c_85_percent",
    0.85,
    1.0,
    100.0,
    "Benchmark objective profile with an 85% threshold.",
)
DEPLOYMENT_OBJECTIVE = H2SObjectiveProfile(
    "deployment_90_percent",
    0.90,
    1.0,
    100.0,
    "Public case study reports a 90% operating target and a 90.2% median for 2025; not independent validation.",
)
HISTORICAL_OBJECTIVE = H2SObjectiveProfile(
    "historical_95_percent",
    0.95,
    1.0,
    100.0,
    "Historical benchmark configuration; not a verified operating target.",
)
H2S_OBJECTIVE_PROFILES = MappingProxyType(
    {profile.name: profile for profile in (ARC0879C_OBJECTIVE, DEPLOYMENT_OBJECTIVE, HISTORICAL_OBJECTIVE)}
)


H2S_SCENARIO_CONTRACTS = MappingProxyType({
    H2SScenario.NOMINAL: H2SScenarioContract(H2SScenario.NOMINAL, None, 1.0),
    H2SScenario.LOAD_SHIFT: H2SScenarioContract(H2SScenario.LOAD_SHIFT, 2_000, 2.0),
})


# caustic pump PDP-65322: 1.008 L/h per rpm
_CAUSTIC_ML_PER_MIN_PER_RPM = 1.008 * 1000.0 / 60.0
# bleach pumps PDP-65313/14: 1.632 L/h per rpm
_BLEACH_ML_PER_MIN_PER_RPM = 1.632 * 1000.0 / 60.0
_PUMP_DEVICE_NAMES = ("A", "B")
_PRESSURE_PA = 101325.0


@dataclass(frozen=True)
class SetpointRange:
    """The agent's setpoint bounds, the setpoint a direct-dosing loop holds, and the operator's local setpoint."""

    low: float
    high: float
    default: float
    operator: float


@dataclass(frozen=True)
class MeteringPumpLoop:
    """A PI loop trimming a duty/standby pair of metering pumps from an analyzer reading."""

    setpoint: SetpointRange
    controller: PIControllerParams  # output_min/output_max are the pump speed bounds (rpm)
    flow_l_per_h_per_rpm: tuple[float, float]
    device: str
    stop_rpm: float
    max_ramp: float  # rpm per hour
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int
    drive: Drive | None = None


@dataclass(frozen=True)
class MakeupValveLoop:
    """A PI loop setting the makeup valve from the metered makeup flow, cut off above a high sump level."""

    setpoint: SetpointRange
    controller: PIControllerParams  # output_min/output_max are the valve position bounds (%)
    position_knots_pct: tuple[float, ...]
    flow_knots_l_per_min: tuple[float, ...]
    close_level_mm: float
    reopen_level_mm: float
    flow_max_l_per_min: float
    max_ramp: float  # valve position % per hour
    sensor_noise: float
    sensor_t90: float
    sensor_drift_std_per_sqrt_h: float
    selector_mode: int
    drive: Drive | None = None


@dataclass(frozen=True)
class H2SScrubberConfig:
    dt: float = 1.0 / 12.0  # hours (5-min steps)
    supervisory_period_hours: float = 0.5
    scenario: H2SScenario = H2SScenario.NOMINAL
    objective: H2SObjectiveProfile = ARC0879C_OBJECTIVE
    inlet_h2s_analyzer_min_ppm: float = 0.0
    inlet_h2s_analyzer_max_ppm: float = 100.0
    outlet_h2s_analyzer_min_ppm: float = 0.0
    outlet_h2s_analyzer_max_ppm: float = 30.0  # AI0879B 0–30,000 ppb
    h2s_analyzer_end_tolerance: float = 0.0
    h2s_analyzer_censors_low: bool = True
    loop_modes: LoopModeCodes = LoopModeCodes(remote=32, local=16)
    ph_analyzer_selection: SensorSelection = SensorSelection.AVERAGE
    orp_analyzer_selection: SensorSelection = SensorSelection.AVERAGE

    # ── Caustic dosing loop (pH control) ──────────────────────────
    caustic: MeteringPumpLoop = MeteringPumpLoop(
        setpoint=SetpointRange(low=9.4, high=10.0, default=9.8, operator=9.8),
        controller=PIControllerParams(
            kp=5.0 / _CAUSTIC_ML_PER_MIN_PER_RPM,  # rpm per pH
            ki=1.0 / _CAUSTIC_ML_PER_MIN_PER_RPM,  # rpm per (pH·h)
            ff=15.0 / _CAUSTIC_ML_PER_MIN_PER_RPM,  # resting pump speed (rpm)
            output_min=0.0,
            output_max=125.0,  # rpm
            setpoint_weight=1.0,
        ),
        flow_l_per_h_per_rpm=(1.008, 0.576),
        device="A",
        # A loop output below this speed stops the duty pump while the PI keeps running; it restarts at the same speed.
        stop_rpm=0.0,
        # The plant's caustic output, like its bleach output, steps by several rpm in five minutes, so no ramp limit
        # applies unless one is configured.
        max_ramp=inf,  # rpm per hour
        sensor_noise=0.05,
        sensor_t90=1.1806753322569987,  # old a=0.85 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.85)
        sensor_drift_std_per_sqrt_h=0.0034641016151377543,  # old sigma=0.001/step at dt=1/12 h: sigma/sqrt(dt)
        selector_mode=32,
    )

    # ── Bleach dosing loop (ORP control) ──────────────────────────
    bleach: MeteringPumpLoop = MeteringPumpLoop(
        setpoint=SetpointRange(low=650.0, high=750.0, default=700.0, operator=670.0),  # mV
        controller=PIControllerParams(
            kp=0.1 / _BLEACH_ML_PER_MIN_PER_RPM,  # mV → rpm (small gain, ORP range is large)
            ki=0.02 / _BLEACH_ML_PER_MIN_PER_RPM,  # rpm per (mV·h)
            ff=20.0 / _BLEACH_ML_PER_MIN_PER_RPM,  # resting pump speed (rpm)
            output_min=0.0,
            output_max=125.0,  # rpm
            setpoint_weight=1.0,
        ),
        flow_l_per_h_per_rpm=(1.632, 1.632),
        device="A",
        stop_rpm=0.0,
        # A metering pump follows its speed command within a control period, and the plant's bleach output steps
        # by tens of rpm in five minutes, so no ramp limit applies unless one is configured.
        max_ramp=inf,  # rpm per hour
        sensor_noise=5.0,  # mV
        sensor_t90=0.859904263209681,  # old a=0.8 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.8)
        sensor_drift_std_per_sqrt_h=1.7320508075688772,  # old sigma=0.5/step at dt=1/12 h: sigma/sqrt(dt)
        selector_mode=32,
    )
    # Dosed hypochlorite reaches the mixed liquor through a first-order lag per step (dosing line, injection and
    # mixing), so a bleach change moves the ORP later than a pH change does.
    bleach_mixing_time_constant: float = 0.0  # h; zero means no mixing lag

    # ── Makeup flow loop (level control) ──────────────────────────
    makeup: MakeupValveLoop = MakeupValveLoop(
        setpoint=SetpointRange(low=10.0, high=30.0, default=20.0, operator=19.0),  # L/min
        controller=PIControllerParams(
            kp=5.0,  # valve position % per (L/min)
            ki=2.0,  # valve position % per (L/min·h)
            ff=47.5,  # valve position % for nominal 19 L/min at the illustrative linear curve
            output_min=0.0,
            output_max=100.0,
        ),
        position_knots_pct=(0.0, 100.0),
        flow_knots_l_per_min=(0.0, 40.0),
        close_level_mm=695.0,
        reopen_level_mm=600.0,
        flow_max_l_per_min=40.0,
        max_ramp=50.0,  # valve position percent per hour
        sensor_noise=0.02,  # L/min
        sensor_t90=0.5379746863177401,  # old a=0.7 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.7)
        sensor_drift_std_per_sqrt_h=0.0017320508075688772,  # old sigma=0.0005/step at dt=1/12 h: sigma/sqrt(dt)
        selector_mode=32,
    )

    # ── Sump chemistry ────────────────────────────────────────────
    sump_geometry: LevelGeometry = PrismaticGeometry(area_m2=pi * 2.896**2 / 4.0)  # sump integral to a 2.896 m tower
    sump_level_min_m: float = 0.05  # numerical floor; the level gauge spans 0–0.7 m
    sump_level_max_m: float = 0.7
    sump_nominal_level_m: float = 0.595
    sump_overflow_crest_m: float = 0.585  # puts the head near 1 cm at 23 L/min makeup
    sump_overflow_pipe_diameter_m: float = 0.075
    sump_overflow_discharge_coefficient: float = 0.6
    sump_initial_temperature_c: float = 25.0
    sump_substeps: int = 10
    # Initial liquor: free chlorine near 200 mg/L as NaOCl, a chloride background and a small hydroxide excess.
    sump_initial_free_chlorine_mol_per_m3: float = 2.7
    sump_initial_chloride_mol_per_m3: float = 30.0
    sump_initial_excess_base_mol_per_m3: float = 0.1

    # ── Dosing stocks ─────────────────────────────────────────────
    # 50 % NaOH at 1.515 kg/L (https://www.laboratorynotes.com/molarity-of-50-percent-sodium-hydroxide-naoh/).
    caustic_mass_fraction: float = 0.5
    caustic_density_kg_per_l: float = 1.515
    # Trade-strength (12.5 %) sodium hypochlorite, about 150 g/L available Cl2 at 1.2 kg/L.
    hypochlorite_available_cl2_g_per_l: float = 150.0
    hypochlorite_density_kg_per_l: float = 1.2
    hypochlorite_excess_naoh_g_per_l: float = 0.0
    # Share of absorbed sulfide hypochlorite takes to sulfate; the rest stops at elemental sulfur.
    sulfate_fraction: float = 1.0
    # Free chlorine's first-order self-decomposition in the sump at 20 C, and its activation temperature Ea/R.
    hypochlorite_decay: HypochloriteDecayParams = HypochloriteDecayParams(0.0, 0.0)
    # Free chlorine consumed by co-absorbed reductants other than H2S, per m3 of gas treated, in an oxidising liquor, and
    # the sump's free chlorine at which that demand halves.
    gas_oxidant_demand_mmol_per_m3: float = 0.0
    gas_oxidant_half_saturation_mol_per_m3: float = 0.1
    # Share of absorbed sulfide retained as reduced sulfur (booked as thiosulfate, oxidised by the gas's oxygen) instead of
    # meeting hypochlorite at once, and that pool's second-order oxidation rate by free chlorine.
    sulfide_retained_fraction: float = 0.0
    thiosulfate_oxidation_m3_per_mol_h: float = 0.0

    # ── ORP electrode ─────────────────────────────────────────────
    # Placeholder to be fitted: an Ag/AgCl reference sits about -197 mV from SHE, and a Pt electrode's
    # mixed potential in chlorinated liquor reads further below the ideal HOCl/Cl- couple.
    electrode: ElectrodeCalibration = ElectrodeCalibration(-400.0, 1.0)

    # ── Contactor ─────────────────────────────────────────────────
    contactor: ContactorParams = ContactorParams(
        ntu_ref=3.0,
        nominal_gas_flow=500.0,  # m³/h at which the contactor has ntu_ref transfer units
        gas_flow_exponent=-0.3,
        liquid_flow_exponent=0.3,
        liquid_resistance=0.5,
        co2_liquid_film_m_per_s=1e-4,
        co2_transfer_m3_per_h=720.0,
    )
    recirc_flow: float = 118.0  # m³/h, fixed recirculation rate

    # ── Gas source ────────────────────────────────────────────────
    gas_source: GasSourceParams = GasSourceParams(
        mean_gas_flow=500.0,
        gas_flow_amplitude=100.0,
        min_gas_flow=200.0,
        max_gas_flow=800.0,
        mean_h2s_ppm=50.0,
        h2s_amplitude=20.0,
    )
    synthetic_gas_temperature_c: float = 25.0
    # Ambient-air CO2 (~420 ppmv, NOAA global mean, https://gml.noaa.gov/ccgg/trends/global.html) as a
    # first-principles placeholder for the inlet gas; to be fitted, since process air can carry far more.
    inlet_co2_ppm: float = 420.0
    # Water the gas takes up from the liquor per m3 passed: its humidity rise through the contactor. Evaporation leaves the
    # solutes behind, so less liquor overflows for the same makeup (saturated air holds ~9 g/m3 at 10 C, ~17 at 20 C).
    gas_humidity_gain_g_per_m3: float = 0.0
    # Softened makeup's bicarbonate alkalinity; softening swaps hardness for sodium, so it enters as NaHCO3.
    makeup_alkalinity_mol_per_m3: float = 0.0
    steps_per_day: int = 288

    # ── Reward ────────────────────────────────────────────────────
    cost_weight: float = 0.12  # Preserves the prior tradeoff for 5-minute steps after integrating $/h.
    caustic_unit_cost: float = 0.4536  # $/h per rpm.
    bleach_unit_cost: float = 1.355  # $/h per rpm (1.632 L/h per rpm × $0.83/L)
    makeup_unit_cost: float = 0.084  # $/h per L/min (plant OPEX tag coefficient)

    def __post_init__(self) -> None:
        if self.caustic.drive is None:
            object.__setattr__(self, "caustic", replace(self.caustic, drive=supervisory_caustic_dosing(self)))
        if self.bleach.drive is None:
            object.__setattr__(self, "bleach", replace(self.bleach, drive=supervisory_bleach_dosing(self)))
        if self.makeup.drive is None:
            object.__setattr__(self, "makeup", replace(self.makeup, drive=supervisory_makeup_dosing(self)))


def direct_dosing(name: str, low: float, high: float, period: int = 1) -> Open:
    """Build a direct open source for a dosing handle."""
    return Open(f"{name}_dose", low, high, period)


def _supervisory_dosing(
    config: H2SScrubberConfig,
    measurement: str,
    name: str,
    setpoint_low: float,
    setpoint_high: float,
    kp: float,
    ki: float,
    ff: float,
    output_low: float,
    output_high: float,
    setpoint_weight: float,
) -> Loop:
    controller = PIControllerAdapter(
        PIControllerParams(
            kp=kp,
            ki=ki,
            ff=ff,
            output_min=output_low,
            output_max=output_high,
            setpoint_weight=setpoint_weight,
        ),
        initial_output=ff,
    )
    return Loop(
        controller,
        measurement,
        Open(f"{name}_setpoint", setpoint_low, setpoint_high, round(config.supervisory_period_hours / config.dt)),
        config.loop_modes,
    )


def _feedforward_dosing(
    config: H2SScrubberConfig,
    measurement: str,
    setpoint: float,
    kp: float,
    ki: float,
    ff: float,
    output_low: float,
    output_high: float,
    setpoint_weight: float,
    residual: Open,
) -> Loop:
    controller = PIControllerAdapter(
        PIControllerParams(
            kp=kp,
            ki=ki,
            ff=ff,
            output_min=output_low,
            output_max=output_high,
            setpoint_weight=setpoint_weight,
        ),
        initial_output=ff,
    )
    period = round(config.supervisory_period_hours / config.dt)
    return Loop(controller, measurement, Fixed(setpoint), config.loop_modes, replace(residual, period=period))


def supervisory_caustic_dosing(config: H2SScrubberConfig) -> Loop:
    return _supervisory_dosing(
        config,
        "ph",
        "caustic",
        config.caustic.setpoint.low,
        config.caustic.setpoint.high,
        config.caustic.controller.kp,
        config.caustic.controller.ki,
        config.caustic.controller.ff,
        config.caustic.controller.output_min,
        config.caustic.controller.output_max,
        config.caustic.controller.setpoint_weight,
    )


def supervisory_bleach_dosing(config: H2SScrubberConfig) -> Loop:
    return _supervisory_dosing(
        config,
        "orp",
        "bleach",
        config.bleach.setpoint.low,
        config.bleach.setpoint.high,
        config.bleach.controller.kp,
        config.bleach.controller.ki,
        config.bleach.controller.ff,
        config.bleach.controller.output_min,
        config.bleach.controller.output_max,
        config.bleach.controller.setpoint_weight,
    )


def supervisory_makeup_dosing(config: H2SScrubberConfig) -> Loop:
    return _supervisory_dosing(
        config,
        "makeup_flow",
        "makeup",
        config.makeup.setpoint.low,
        config.makeup.setpoint.high,
        config.makeup.controller.kp,
        config.makeup.controller.ki,
        config.makeup.controller.ff,
        config.makeup.controller.output_min,
        config.makeup.controller.output_max,
        1.0,
    )


def direct_caustic_dosing(config: H2SScrubberConfig) -> Open:
    return direct_dosing("caustic", config.caustic.controller.output_min, config.caustic.controller.output_max, round(config.supervisory_period_hours / config.dt))


def direct_bleach_dosing(config: H2SScrubberConfig) -> Open:
    return direct_dosing("bleach", config.bleach.controller.output_min, config.bleach.controller.output_max, round(config.supervisory_period_hours / config.dt))


def direct_makeup_dosing(config: H2SScrubberConfig) -> Open:
    return direct_dosing(
        "makeup",
        config.makeup.controller.output_min,
        config.makeup.controller.output_max,
        round(config.supervisory_period_hours / config.dt),
    )


def get_action_space(config: H2SScrubberConfig) -> ActionSpace:
    if config.caustic.drive is None or config.bleach.drive is None or config.makeup.drive is None:
        raise ValueError("every H2S dosing handle must declare a drive")
    drives = (config.caustic.drive, config.bleach.drive, config.makeup.drive)
    return replace(ActionSpace.collect(drives, default_period=1), env_step_period=1)


def feedforward_caustic_dosing(config: H2SScrubberConfig, residual: Open) -> Loop:
    return _feedforward_dosing(
        config,
        "ph",
        config.caustic.setpoint.default,
        config.caustic.controller.kp,
        config.caustic.controller.ki,
        config.caustic.controller.ff,
        config.caustic.controller.output_min,
        config.caustic.controller.output_max,
        config.caustic.controller.setpoint_weight,
        residual,
    )


def feedforward_bleach_dosing(config: H2SScrubberConfig, residual: Open) -> Loop:
    return _feedforward_dosing(
        config,
        "orp",
        config.bleach.setpoint.default,
        config.bleach.controller.kp,
        config.bleach.controller.ki,
        config.bleach.controller.ff,
        config.bleach.controller.output_min,
        config.bleach.controller.output_max,
        config.bleach.controller.setpoint_weight,
        residual,
    )


def feedforward_makeup_dosing(config: H2SScrubberConfig, residual: Open) -> Loop:
    return _feedforward_dosing(
        config,
        "makeup_flow",
        config.makeup.setpoint.default,
        config.makeup.controller.kp,
        config.makeup.controller.ki,
        config.makeup.controller.ff,
        config.makeup.controller.output_min,
        config.makeup.controller.output_max,
        1.0,
        residual,
    )


# ── Plant State ───────────────────────────────────────────────────────


@jax_dataclass
class H2SScrubberState:
    step_count: jax.Array
    controls: ControlSlotsState
    ph_analyzer_a: SensorState
    ph_analyzer_b: SensorState
    orp_analyzer_a: SensorState
    orp_analyzer_b: SensorState
    mixed_bleach_flow: jax.Array  # L/h of dosed hypochlorite reaching the liquor
    gas_source: GasSourceState
    sump: HoldupState
    sump_temperature_c: jax.Array
    caustic_loop: DosingSystemState
    bleach_loop: DosingSystemState
    makeup_loop: DosingSystemState
    makeup_valve_closed: jax.Array


@jax_dataclass
class ScrubberLiquidParams:
    """Dosing-stock strengths and the ORP electrode calibration."""

    caustic_mass_fraction: float | jax.Array
    caustic_density_kg_per_l: float | jax.Array
    hypochlorite_available_cl2_g_per_l: float | jax.Array
    hypochlorite_density_kg_per_l: float | jax.Array
    hypochlorite_excess_naoh_g_per_l: float | jax.Array
    electrode: ElectrodeCalibration
    hypochlorite_decay: HypochloriteDecayParams
    gas_oxidant_demand_mmol_per_m3: float | jax.Array
    gas_oxidant_half_saturation_mol_per_m3: float | jax.Array
    thiosulfate_oxidation: ThiosulfateOxidationParams
    sulfide_retained_fraction: float | jax.Array
    # Multiplies the makeup's bicarbonate alkalinity, so a calibration can trace it over a replayed makeup profile.
    makeup_alkalinity_scale: float | jax.Array = 1.0
    gas_humidity_gain_g_per_m3: float | jax.Array = 0.0


@jax_dataclass
class H2SDynamicParams:
    """The subset of H2SScrubberConfig calibration can vary, bundled as one pytree.

    Passing this explicitly to `reset`/`step` (instead of relying on the
    values `make_h2s_scrubber_benchmark` closed over from `config`) lets a
    caller that varies these values across many calls — e.g. a calibration
    loop — JIT-compile `reset`/`step` once and reuse that compilation, rather
    than rebuilding the benchmark (and retracing from scratch) on every call.
    """

    sump: HoldupParams
    liquid: ScrubberLiquidParams
    contactor: ContactorParams
    caustic: DosingSystemParams
    bleach: DosingSystemParams
    makeup: DosingSystemParams
    caustic_controller: PIControllerParams
    bleach_controller: PIControllerParams
    makeup_controller: PIControllerParams


@jax_dataclass
class ScrubberOperation:
    """Per-step plant operation the controllers do not choose, replayed or held constant.

    Each chemical's pump flags mark which of its A/B dosing pumps runs; with none running, nothing is dosed. Each
    loop (caustic, bleach, makeup) follows its logged mode: the agent's setpoint, its local setpoint, or a manual output.
    The contactor's H2S transfer units scale with the packing's condition, which maintenance and fouling change; the pH
    PI's setpoint kick may differ between those regimes, and a bleach pump's flow per rpm may change between them too.
    """

    caustic_pumps: jax.Array  # (steps, 2) running flags
    bleach_pumps: jax.Array
    modes: jax.Array  # (steps, 3) mode codes
    local_setpoints: jax.Array  # (steps, 3)
    manual_outputs: jax.Array  # (steps, 3) pump rpm, pump rpm, valve %
    contactor_ntu_scale: jax.Array  # (steps,) multiplier on the configured H2S transfer units
    caustic_setpoint_weight: jax.Array  # (steps,) the pH PI's proportional setpoint weight
    bleach_pump_flow_l_per_h_per_rpm: jax.Array  # (steps, 2) pumps A and B


@jax_dataclass
class MakeupWater:
    """Per-step makeup-water quality, replayed or held at the configured constant."""

    alkalinity_mol_per_m3: jax.Array  # (steps,) bicarbonate, entering with sodium


def constant_operation(config: H2SScrubberConfig) -> ScrubberOperation:
    """The configured pumps, modes and local setpoints at every step; manual loops hold their feed-forward output."""

    def running(device: str):
        return jnp.array([[name == device for name in _PUMP_DEVICE_NAMES]])

    return ScrubberOperation(
        caustic_pumps=running(config.caustic.device),
        bleach_pumps=running(config.bleach.device),
        modes=jnp.array([[config.caustic.selector_mode, config.bleach.selector_mode, config.makeup.selector_mode]], dtype=jnp.int32),
        local_setpoints=jnp.array([[config.caustic.setpoint.operator, config.bleach.setpoint.operator, config.makeup.setpoint.operator]]),
        manual_outputs=jnp.array([[config.caustic.controller.ff, config.bleach.controller.ff, config.makeup.controller.ff]]),
        contactor_ntu_scale=jnp.ones(1),
        caustic_setpoint_weight=jnp.array([config.caustic.controller.setpoint_weight]),
        bleach_pump_flow_l_per_h_per_rpm=jnp.array([config.bleach.flow_l_per_h_per_rpm]),
    )


# ── Benchmark Factory ─────────────────────────────────────────────────


def scrubber_sump_params(config: H2SScrubberConfig) -> HoldupParams:
    """Sump wet-domain floor, level geometry and overflow weir for a scrubber configuration."""
    return sump_params(
        config.sump_level_min_m,
        geometry=config.sump_geometry,
        overflow_crest_m=config.sump_overflow_crest_m,
        overflow_pipe_diameter_m=config.sump_overflow_pipe_diameter_m,
        overflow_discharge_coefficient=config.sump_overflow_discharge_coefficient,
    )


def scrubber_liquid_params(config: H2SScrubberConfig) -> ScrubberLiquidParams:
    """Stock strengths and ORP calibration for a scrubber configuration."""
    return ScrubberLiquidParams(
        caustic_mass_fraction=config.caustic_mass_fraction,
        caustic_density_kg_per_l=config.caustic_density_kg_per_l,
        hypochlorite_available_cl2_g_per_l=config.hypochlorite_available_cl2_g_per_l,
        hypochlorite_density_kg_per_l=config.hypochlorite_density_kg_per_l,
        hypochlorite_excess_naoh_g_per_l=config.hypochlorite_excess_naoh_g_per_l,
        electrode=config.electrode,
        hypochlorite_decay=config.hypochlorite_decay,
        gas_oxidant_demand_mmol_per_m3=config.gas_oxidant_demand_mmol_per_m3,
        gas_oxidant_half_saturation_mol_per_m3=config.gas_oxidant_half_saturation_mol_per_m3,
        thiosulfate_oxidation=ThiosulfateOxidationParams(config.thiosulfate_oxidation_m3_per_mol_h),
        sulfide_retained_fraction=config.sulfide_retained_fraction,
        gas_humidity_gain_g_per_m3=config.gas_humidity_gain_g_per_m3,
    )


def scrubber_dynamic_params(config: H2SScrubberConfig) -> H2SDynamicParams:
    """The calibratable parameters a scrubber configuration sets, as the traced pytree `reset`/`step` accept."""
    caustic_params = DosingSystemParams(
        sensor_noise_std=0.0,
        sensor_t90=0.0,
        sensor_drift_std_per_sqrt_h=0.0,
        output_min=config.caustic.controller.output_min,
        output_max=config.caustic.controller.output_max,
        max_ramp_up=config.caustic.max_ramp,
        max_ramp_down=config.caustic.max_ramp,
    )

    bleach_params = DosingSystemParams(
        sensor_noise_std=0.0,
        sensor_t90=0.0,
        sensor_drift_std_per_sqrt_h=0.0,
        output_min=config.bleach.controller.output_min,
        output_max=config.bleach.controller.output_max,
        max_ramp_up=config.bleach.max_ramp,
        max_ramp_down=config.bleach.max_ramp,
    )

    makeup_params = DosingSystemParams(
        sensor_noise_std=config.makeup.sensor_noise,
        sensor_t90=config.makeup.sensor_t90,
        sensor_drift_std_per_sqrt_h=config.makeup.sensor_drift_std_per_sqrt_h,
        output_min=config.makeup.controller.output_min,
        output_max=config.makeup.controller.output_max,
        max_ramp_up=config.makeup.max_ramp,
        max_ramp_down=config.makeup.max_ramp,
    )

    return H2SDynamicParams(
        sump=scrubber_sump_params(config),
        liquid=scrubber_liquid_params(config),
        contactor=config.contactor,
        caustic=caustic_params,
        bleach=bleach_params,
        makeup=makeup_params,
        caustic_controller=config.caustic.controller,
        bleach_controller=config.bleach.controller,
        makeup_controller=config.makeup.controller,
    )


def make_h2s_scrubber_benchmark(
    config: H2SScrubberConfig,
    gas_trajectory: GasSourceTrajectory | None = None,
    operation: ScrubberOperation | None = None,
    makeup_water: MakeupWater | None = None,
) -> tuple[
    Callable[..., tuple[H2SScrubberState, jax.Array]],
    Callable[..., tuple[H2SScrubberState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]],
]:
    if not isfinite(config.dt) or not isfinite(config.supervisory_period_hours):
        raise ValueError("process and supervisory periods must be finite")
    if config.dt <= 0.0 or config.supervisory_period_hours <= 0.0:
        raise ValueError("process and supervisory periods must be positive")
    if not isfinite(config.synthetic_gas_temperature_c):
        raise ValueError("synthetic gas temperature must be finite")
    if (
        not isfinite(config.objective.target_efficiency)
        or not 0.0 <= config.objective.target_efficiency <= 1.0
        or not isfinite(config.objective.outlet_h2s_limit_ppm)
        or config.objective.outlet_h2s_limit_ppm < 0.0
        or not isfinite(config.objective.efficiency_penalty_weight)
        or config.objective.efficiency_penalty_weight < 0.0
    ):
        raise ValueError("objective profile values must be finite and within their physical ranges")
    period_steps_float = config.supervisory_period_hours / config.dt
    supervisory_period_steps = int(round(period_steps_float))
    if not isclose(period_steps_float, supervisory_period_steps):
        raise ValueError("supervisory period must be a multiple of the process step")
    if config.caustic.device not in _PUMP_DEVICE_NAMES or config.bleach.device not in _PUMP_DEVICE_NAMES:
        raise ValueError("selected chemical pump must be A or B")
    pump_rates = (*config.caustic.flow_l_per_h_per_rpm, *config.bleach.flow_l_per_h_per_rpm)
    if len(config.caustic.flow_l_per_h_per_rpm) != 2 or len(config.bleach.flow_l_per_h_per_rpm) != 2:
        raise ValueError("chemical pump curves must define A and B flow rates")
    if any(not isfinite(rate) or rate <= 0.0 for rate in pump_rates):
        raise ValueError("chemical pump flow rates must be finite and positive")
    inlet_analyzer = AnalyzerRange(
        config.inlet_h2s_analyzer_min_ppm, config.inlet_h2s_analyzer_max_ppm, config.h2s_analyzer_end_tolerance, config.h2s_analyzer_censors_low
    )
    outlet_analyzer = AnalyzerRange(
        config.outlet_h2s_analyzer_min_ppm, config.outlet_h2s_analyzer_max_ppm, config.h2s_analyzer_end_tolerance, config.h2s_analyzer_censors_low
    )
    if (
        not isfinite(config.makeup.reopen_level_mm)
        or not isfinite(config.makeup.close_level_mm)
        or config.makeup.reopen_level_mm >= config.makeup.close_level_mm
    ):
        raise ValueError("makeup valve level thresholds must be finite and increasing")

    scenario = H2S_SCENARIO_CONTRACTS[config.scenario]
    plant_operation = constant_operation(config) if operation is None else operation
    config.loop_modes.check(plant_operation.modes)
    dt = jnp.array(config.dt)
    bleach_mixing_time_constant = config.bleach_mixing_time_constant
    inlet_co2_ppm = jnp.array(config.inlet_co2_ppm)
    makeup_quality = MakeupWater(jnp.array([config.makeup_alkalinity_mol_per_m3])) if makeup_water is None else makeup_water
    recirc_flow = jnp.array(config.recirc_flow)
    target_eff = jnp.array(config.objective.target_efficiency)
    outlet_limit = jnp.array(config.objective.outlet_h2s_limit_ppm)
    eff_penalty_w = jnp.array(config.objective.efficiency_penalty_weight)
    cost_w = jnp.array(config.cost_weight)
    caustic_pump_model = CalibratedFlowActuator(
        names=_PUMP_DEVICE_NAMES,
        command_knots=jnp.array([[0.0, config.caustic.controller.output_max], [0.0, config.caustic.controller.output_max]]),
        flow_knots=jnp.array(
            [
                [0.0, config.caustic.controller.output_max * rate]
                for rate in config.caustic.flow_l_per_h_per_rpm
            ]
        ),
        min_command=jnp.array([config.caustic.controller.output_min, config.caustic.controller.output_min]),
        max_command=jnp.array([config.caustic.controller.output_max, config.caustic.controller.output_max]),
        command_unit="rpm",
        flow_unit="L/h",
    )
    bleach_pump_model = CalibratedFlowActuator(
        names=_PUMP_DEVICE_NAMES,
        command_knots=jnp.array([[0.0, config.bleach.controller.output_max], [0.0, config.bleach.controller.output_max]]),
        flow_knots=jnp.array(
            [
                [0.0, config.bleach.controller.output_max * rate]
                for rate in config.bleach.flow_l_per_h_per_rpm
            ]
        ),
        min_command=jnp.array([config.bleach.controller.output_min, config.bleach.controller.output_min]),
        max_command=jnp.array([config.bleach.controller.output_max, config.bleach.controller.output_max]),
        command_unit="rpm",
        flow_unit="L/h",
    )
    makeup_valve_model = CalibratedFlowActuator(
        names=("makeup",),
        command_knots=jnp.array([config.makeup.position_knots_pct]),
        flow_knots=jnp.array([config.makeup.flow_knots_l_per_min]),
        min_command=jnp.array([config.makeup.controller.output_min]),
        max_command=jnp.array([config.makeup.controller.output_max]),
        command_unit="%",
        flow_unit="L/min",
    )

    # Build sub-module params
    gas_params = replace(
        config.gas_source,
        steps_per_day=config.steps_per_day,
        load_shift_step=scenario.load_shift_step,
        load_shift_multiplier=scenario.load_shift_multiplier,
    )

    default_dynamic = scrubber_dynamic_params(config)

    # Cost per pump unit per step
    caustic_cost = jnp.array(config.caustic_unit_cost)
    bleach_cost = jnp.array(config.bleach_unit_cost)
    makeup_cost = jnp.array(config.makeup_unit_cost)

    # Observation normalization constants
    ph_scale = jnp.array(config.caustic.setpoint.high - config.caustic.setpoint.low)
    orp_scale = jnp.array(config.bleach.setpoint.high - config.bleach.setpoint.low)
    level_scale = jnp.array(config.sump_level_max_m)
    h2s_scale = jnp.array(config.gas_source.mean_h2s_ppm * 2.0)
    flow_scale = jnp.array(config.gas_source.mean_gas_flow)
    steps_per_day = jnp.array(config.steps_per_day, dtype=jnp.float32)
    ph_sensor_params = SensorParams(
        sensor_class=SensorClass(t90=config.caustic.sensor_t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.caustic.sensor_noise,
        drift_std_per_sqrt_h=config.caustic.sensor_drift_std_per_sqrt_h,
        noise_period=config.dt,
    )
    orp_sensor_params = SensorParams(
        sensor_class=SensorClass(t90=config.bleach.sensor_t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.bleach.sensor_noise,
        drift_std_per_sqrt_h=config.bleach.sensor_drift_std_per_sqrt_h,
        noise_period=config.dt,
    )
    if config.caustic.drive is None or config.bleach.drive is None or config.makeup.drive is None:
        raise ValueError("every H2S dosing handle must declare a drive")
    drives = {
        "caustic": config.caustic.drive,
        "bleach": config.bleach.drive,
        "makeup": config.makeup.drive,
    }
    action_space = get_action_space(config)
    if len(action_space.names) != 3:
        raise ValueError("each H2S dosing handle must declare exactly one open action")
    def runtime_drives(dynamic: H2SDynamicParams, running: ScrubberOperation) -> dict[str, Drive]:
        params = {
            "caustic": replace(dynamic.caustic_controller, setpoint_weight=running.caustic_setpoint_weight),
            "bleach": dynamic.bleach_controller,
            "makeup": dynamic.makeup_controller,
        }
        result: dict[str, Drive] = {}
        for name, drive in drives.items():
            if not isinstance(drive, Loop):
                result[name] = drive
                continue
            controller_params = params[name]
            controller = drive.controller
            if not isinstance(controller, PIControllerAdapter):
                raise TypeError("H2S loop drives require the shared PI controller adapter")
            result[name] = replace(
                drive,
                controller=PIControllerAdapter(controller_params, initial_output=controller_params.ff),
            )
        return result

    def reset(
        rng_key: jax.Array,
        dynamic: H2SDynamicParams = default_dynamic,
    ) -> tuple[H2SScrubberState, jax.Array]:
        k1, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(rng_key, 8)

        gas_state = gas_reset(k1)
        sump_state = initial_sump(
            config.sump_geometry.volume_m3(config.sump_nominal_level_m),
            config.sulfate_fraction,
            config.sump_initial_free_chlorine_mol_per_m3 * scenario.load_shift_multiplier,
            config.sump_initial_chloride_mol_per_m3,
            config.sump_initial_excess_base_mol_per_m3,
        )
        sump_temperature = jnp.array(config.sump_initial_temperature_c)
        init_ph, init_orp = liquor_readings(
            sump_concentrations(sump_state, config.sulfate_fraction), sump_temperature, dynamic.liquid.electrode
        )
        caustic_state = dosing_reset(init_ph, dynamic.caustic_controller.ff, k3)
        bleach_state = dosing_reset(init_orp, dynamic.bleach_controller.ff, k4)
        makeup_valve_closed = jnp.asarray(
            config.sump_nominal_level_m * 1000.0 >= config.makeup.close_level_mm
        )
        makeup_initial_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            dynamic.makeup_controller.ff,
        )
        makeup_initial_flow = makeup_valve_model.deliver(makeup_initial_position, 0).flow
        makeup_state = dosing_reset(
            makeup_initial_flow,
            makeup_initial_position,
            k5,
        )

        initial_running = held_sample(plant_operation, jnp.array(0, dtype=jnp.int32))
        initial_drives = runtime_drives(dynamic, initial_running)
        plant = H2SScrubberState(
            step_count=jnp.array(0, dtype=jnp.int32),
            controls=initial_state(initial_drives, action_space, k9),
            ph_analyzer_a=sensor_reset(init_ph, ph_sensor_params, k6),
            ph_analyzer_b=sensor_reset(init_ph, ph_sensor_params, k7),
            orp_analyzer_a=sensor_reset(init_orp, orp_sensor_params, k8),
            orp_analyzer_b=sensor_reset(init_orp, orp_sensor_params, k9),
            mixed_bleach_flow=bleach_pump_model.deliver(dynamic.bleach_controller.ff, 0).flow,
            gas_source=gas_state,
            sump=sump_state,
            sump_temperature_c=sump_temperature,
            caustic_loop=caustic_state,
            bleach_loop=bleach_state,
            makeup_loop=makeup_state,
            makeup_valve_closed=makeup_valve_closed,
        )

        obs = _build_obs(plant, jnp.array(0.0), jnp.array(0.0), jnp.array(0.0), jnp.array(1.0))
        return plant, obs

    def step(
        state: H2SScrubberState,
        action: jax.Array,
        rng_key: jax.Array,
        dynamic: H2SDynamicParams = default_dynamic,
    ) -> tuple[H2SScrubberState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        k_gas = jax.random.split(rng_key, 8)[0]

        running = held_sample(plant_operation, state.step_count)
        latched_controls = latch_open_actions(action_space, state.controls, action_space.decode(action))
        held_action = jnp.stack(tuple(latched_controls.held_open_values[name] for name in action_space.names))
        ph_sp, orp_sp, makeup_flow_sp = config.loop_modes.setpoint(running.modes, held_action, running.local_setpoints)
        selected_setpoints = jnp.stack((ph_sp, orp_sp, makeup_flow_sp))
        selected_open_values = {
            collect_open_sources((drive,))[0].name: selected_setpoints[index]
            for index, drive in enumerate(drives.values())
        }
        control_state = latched_controls._replace(held_open_values=selected_open_values)
        caustic_manual, bleach_manual, makeup_manual = config.loop_modes.is_manual(running.modes)
        caustic_manual_output, bleach_manual_output, makeup_manual_output = running.manual_outputs
        caustic_on, bleach_on = jnp.any(running.caustic_pumps), jnp.any(running.bleach_pumps)
        # A loop with no pump running doses nothing, so it tracks a stopped output rather than integrating against it.
        caustic_manual, caustic_manual_output = caustic_manual | ~caustic_on, jnp.where(caustic_on, caustic_manual_output, 0.0)
        bleach_manual, bleach_manual_output = bleach_manual | ~bleach_on, jnp.where(bleach_on, bleach_manual_output, 0.0)

        # ── 2. Gas source ─────────────────────────────────────────
        if gas_trajectory is None:
            new_gas, gas_flow, h2s_ppm = gas_step(
                state.gas_source,
                state.step_count,
                gas_params,
                k_gas,
            )
            gas_temperature = jnp.array(config.synthetic_gas_temperature_c)
        else:
            new_gas = state.gas_source
            gas_flow, h2s_ppm, gas_temperature = trajectory_step(gas_trajectory, state.step_count)

        # ── 3. Dosing loops: process true PVs from sump ──────────
        liquor = sump_concentrations(state.sump, config.sulfate_fraction)
        true_ph, true_orp = liquor_readings(liquor, state.sump_temperature_c, dynamic.liquid.electrode)
        new_ph_a, ph_a = sensor_step(state.ph_analyzer_a, true_ph, ph_sensor_params, dt)
        new_ph_b, ph_b = sensor_step(state.ph_analyzer_b, true_ph, ph_sensor_params, dt)
        new_orp_a, orp_a = sensor_step(state.orp_analyzer_a, true_orp, orp_sensor_params, dt)
        new_orp_b, orp_b = sensor_step(state.orp_analyzer_b, true_orp, orp_sensor_params, dt)
        sensed_ph = select_redundant_measurement(jnp.stack((ph_a, ph_b)), config.ph_analyzer_selection)
        sensed_orp = select_redundant_measurement(jnp.stack((orp_a, orp_b)), config.orp_analyzer_selection)
        true_level = state.sump.volume_m3
        makeup_valve_closed = hysteresis_state(
            state.makeup_valve_closed,
            config.sump_geometry.level_m(state.sump.volume_m3) * 1000.0,
            config.makeup.reopen_level_mm,
            config.makeup.close_level_mm,
        )
        true_makeup_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            state.makeup_loop.actuator_output,
        )
        true_makeup_flow = makeup_valve_model.deliver(true_makeup_position, 0).flow

        caustic_sensor, sensed_ph = dosing_sense(state.caustic_loop, true_ph, dynamic.caustic, dt, sensed_ph)
        bleach_sensor, sensed_orp = dosing_sense(state.bleach_loop, true_orp, dynamic.bleach, dt, sensed_orp)
        makeup_sensor, sensed_makeup_flow = dosing_sense(state.makeup_loop, true_makeup_flow, dynamic.makeup, dt)
        active_drives = runtime_drives(dynamic, running)
        active_bounds = {
            "caustic": (dynamic.caustic.output_min, dynamic.caustic.output_max),
            "bleach": (dynamic.bleach.output_min, dynamic.bleach.output_max),
            "makeup": (dynamic.makeup.output_min, dynamic.makeup.output_max),
        }
        control_output = step_controls(
            active_drives,
            (),
            active_bounds,
            control_state,
            state.step_count * dt,
            None,
            {"ph": sensed_ph, "orp": sensed_orp, "makeup_flow": sensed_makeup_flow},
            dt,
        )
        raw_commands = control_output.commands
        caustic_command = jnp.where(caustic_manual, caustic_manual_output, raw_commands["caustic"])
        bleach_command = jnp.where(bleach_manual, bleach_manual_output, raw_commands["bleach"])
        makeup_command = jnp.where(makeup_manual, makeup_manual_output, raw_commands["makeup"])

        controller_params = {
            "caustic": replace(dynamic.caustic_controller, setpoint_weight=running.caustic_setpoint_weight),
            "bleach": dynamic.bleach_controller,
            "makeup": dynamic.makeup_controller,
        }
        def controller_record(
            name: str,
            drive: Drive,
            params: DosingSystemParams,
            measurement: jax.Array,
            direct_setpoint: jax.Array,
            manual: jax.Array,
            command: jax.Array,
        ) -> tuple[jax.Array | None, PIControllerState | None]:
            if not isinstance(drive, Loop):
                return None, None
            controller_state = control_output.state.loop_states[name]
            if not isinstance(controller_state, PIControllerState):
                raise TypeError("H2S dosing loops require PIControllerState")
            setpoint = control_output.loops[name].setpoint
            pi_output = jnp.clip(control_output.loops[name].raw_output, params.output_min, params.output_max)
            tracked = track_output(controller_state, measurement, setpoint, command, controller_params[name])
            next_controller = PIControllerState(integral=jnp.where(manual, tracked.integral, controller_state.integral))
            return pi_output, next_controller

        caustic_pi, caustic_controller_state = controller_record(
            "caustic", active_drives["caustic"], dynamic.caustic, sensed_ph,
            jnp.asarray(config.caustic.setpoint.default), caustic_manual, caustic_command,
        )
        bleach_pi, bleach_controller_state = controller_record(
            "bleach", active_drives["bleach"], dynamic.bleach, sensed_orp,
            jnp.asarray(config.bleach.setpoint.default), bleach_manual, bleach_command,
        )
        makeup_pi, makeup_controller_state = controller_record(
            "makeup", active_drives["makeup"], dynamic.makeup, sensed_makeup_flow,
            jnp.asarray(config.makeup.setpoint.default), makeup_manual, makeup_command,
        )
        next_loop_states = dict(control_output.state.loop_states)
        for name, controller_state in (
            ("caustic", caustic_controller_state),
            ("bleach", bleach_controller_state),
            ("makeup", makeup_controller_state),
        ):
            if controller_state is not None:
                next_loop_states[name] = controller_state
        next_controls = control_output.state._replace(
            held_open_values=latched_controls.held_open_values,
            loop_states=next_loop_states,
        )
        caustic_state = replace(state.caustic_loop, sensor=caustic_sensor)
        bleach_state = replace(state.bleach_loop, sensor=bleach_sensor)
        makeup_state = replace(state.makeup_loop, sensor=makeup_sensor)
        new_caustic, caustic_pump = dosing_actuate(caustic_state, caustic_command, dynamic.caustic, dt)
        new_bleach, bleach_pump = dosing_actuate(bleach_state, bleach_command, dynamic.bleach, dt)
        new_makeup, makeup_valve_position = dosing_actuate(makeup_state, makeup_command, dynamic.makeup, dt)
        makeup_valve_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            makeup_valve_position,
        )
        makeup_valve_delivery = makeup_valve_model.deliver(makeup_valve_position, 0)
        makeup_valve_position = makeup_valve_delivery.realized_command
        new_makeup = replace(new_makeup, actuator_output=makeup_valve_position)

        caustic_running = caustic_on & (caustic_pump >= config.caustic.stop_rpm)
        bleach_running = bleach_on & (bleach_pump >= config.bleach.stop_rpm)
        caustic_delivery = caustic_pump_model.deliver(caustic_pump, jnp.argmax(running.caustic_pumps), caustic_running)
        bleach_rates = running.bleach_pump_flow_l_per_h_per_rpm
        bleach_curves = replace(bleach_pump_model, flow_knots=jnp.stack([jnp.zeros(2), config.bleach.controller.output_max * bleach_rates], axis=1))
        bleach_delivery = bleach_curves.deliver(bleach_pump, jnp.argmax(running.bleach_pumps), bleach_running)
        caustic_pump = caustic_delivery.realized_command
        bleach_pump = bleach_delivery.realized_command
        mixed_bleach_flow = advance_lag_chain(
            jnp.expand_dims(state.mixed_bleach_flow, axis=0),
            bleach_delivery.flow,
            bleach_mixing_time_constant,
            dt,
        )[0]

        liquid_temperature_k = state.sump_temperature_c + 273.15
        pressure_pa = jnp.array(_PRESSURE_PA)
        caustic_stream = caustic_stock(
            dynamic.liquid.caustic_mass_fraction, dynamic.liquid.caustic_density_kg_per_l, liquid_temperature_k
        ).feed_stream(LIQUID_SCHEMA, caustic_delivery.flow)
        bleach_stream = hypochlorite_stock(
            dynamic.liquid.hypochlorite_available_cl2_g_per_l,
            dynamic.liquid.hypochlorite_density_kg_per_l,
            liquid_temperature_k,
            dynamic.liquid.hypochlorite_excess_naoh_g_per_l,
        ).feed_stream(LIQUID_SCHEMA, mixed_bleach_flow)
        recirculation_stream = Stream(recirc_flow, liquor, liquid_temperature_k, pressure_pa, LIQUID_SCHEMA, Phase.LIQUID)
        # Dosing is injected on the recirculation pump discharge, so the column sees the reacted mixture.
        gas_inlet = GasInlet(gas_flow=gas_flow, h2s_ppm=h2s_ppm, temperature=gas_temperature)
        column = process_column(
            recirculation_stream,
            caustic_stream,
            bleach_stream,
            gas_inlet,
            liquid_temperature_k,
            pressure_pa,
            config.sulfate_fraction,
            replace(dynamic.contactor, ntu_ref=dynamic.contactor.ntu_ref * running.contactor_ntu_scale),
        )
        contactor_liquor = column.liquor
        contactor_ph = column.ph
        contactor_hydroxide = column.hydroxide
        contactor_oxidant = column.oxidant
        contactor_alkalinity = column.alkalinity
        dissolved_co2 = column.dissolved_co2
        contactor_result = column.removal
        measured_inlet_h2s = inlet_analyzer.read(h2s_ppm)
        measured_outlet_h2s = outlet_analyzer.read(contactor_result.outlet_h2s_ppm)
        outlet_censored = outlet_analyzer.censored(measured_outlet_h2s)
        measured_removal_efficiency = jnp.where(
            measured_inlet_h2s > 0.0,
            jnp.clip(1.0 - measured_outlet_h2s / jnp.maximum(measured_inlet_h2s, 1e-6), 0.0, 1.0),
            0.0,
        )

        # ── 5. Sump: the dosed recirculation returns with the absorbed sulfide ─
        makeup_alkalinity = held_sample(makeup_quality, state.step_count).alkalinity_mol_per_m3 * dynamic.liquid.makeup_alkalinity_scale
        makeup_stream, evaporation_stream = makeup_and_evaporation_streams(
            makeup_valve_delivery.flow,
            makeup_alkalinity,
            liquid_temperature_k,
            pressure_pa,
            gas_flow,
            dynamic.liquid.gas_humidity_gain_g_per_m3,
        )
        absorbed = absorbed_gas_load(
            contactor_result,
            gas_flow,
            inlet_co2_ppm,
            contactor_hydroxide,
            dissolved_co2,
            contactor_liquor[LIQUID_SCHEMA.index("total_carbonate")],
            gas_temperature,
            dynamic.contactor,
            state.sump.volume_m3,
            dt,
            dynamic.liquid.sulfide_retained_fraction,
        )
        sump = advance_sump(
            state.sump,
            {"makeup": makeup_stream, "caustic": caustic_stream, "bleach": bleach_stream, "evaporation": evaporation_stream},
            absorbed.load,
            state.sump_temperature_c,
            dynamic.sump,
            dt,
            config.sump_substeps,
            config.sulfate_fraction,
            dynamic.liquid.hypochlorite_decay,
            FreeChlorineDemandParams(
                gas_flow * dynamic.liquid.gas_oxidant_demand_mmol_per_m3 / 1000.0 / state.sump.volume_m3,
                dynamic.liquid.gas_oxidant_half_saturation_mol_per_m3,
            ),
            dynamic.liquid.thiosulfate_oxidation,
        )
        new_sump = sump.state
        new_sump_temperature, sump_overflow = heat_balance(
            gas_flow,
            gas_temperature,
            state.sump_temperature_c,
            state.sump.volume_m3,
            state.sump.volume_m3,
            new_sump.volume_m3,
            makeup_stream.flow,
            caustic_stream.flow,
            bleach_stream.flow,
            evaporation_stream.flow,
            dt,
        )

        # ── 6. Observation ────────────────────────────────────────
        obs = _build_obs(
            H2SScrubberState(
                step_count=state.step_count + 1,
                controls=next_controls,
                ph_analyzer_a=new_ph_a,
                ph_analyzer_b=new_ph_b,
                orp_analyzer_a=new_orp_a,
                orp_analyzer_b=new_orp_b,
                mixed_bleach_flow=mixed_bleach_flow,
                gas_source=new_gas,
                sump=new_sump,
                sump_temperature_c=new_sump_temperature,
                caustic_loop=new_caustic,
                bleach_loop=new_bleach,
                makeup_loop=new_makeup,
                makeup_valve_closed=makeup_valve_closed,
            ),
            measured_inlet_h2s,
            measured_outlet_h2s,
            gas_flow,
            measured_removal_efficiency,
        )

        # ── 7. Reward ─────────────────────────────────────────────
        # Outlet below the limit is the same as efficiency above 1 - limit/inlet, so either meets the OR goal.
        effective_target = jnp.minimum(
            target_eff,
            1.0 - outlet_limit / jnp.maximum(measured_inlet_h2s, outlet_limit),
        )
        # Efficiency penalty (soft constraint)
        eff_deficit = jnp.maximum(effective_target - measured_removal_efficiency, 0.0)
        eff_penalty = eff_penalty_w * eff_deficit

        opex_rate = caustic_cost * caustic_pump + bleach_cost * bleach_pump + makeup_cost * sensed_makeup_flow
        opex_cost = opex_rate * dt
        reward = -(eff_penalty + cost_w * opex_cost)

        # ── 8. New state ──────────────────────────────────────────
        advanced = H2SScrubberState(
            step_count=state.step_count + 1,
            controls=next_controls,
            ph_analyzer_a=new_ph_a,
            ph_analyzer_b=new_ph_b,
            orp_analyzer_a=new_orp_a,
            orp_analyzer_b=new_orp_b,
            mixed_bleach_flow=mixed_bleach_flow,
            gas_source=new_gas,
            sump=new_sump,
            sump_temperature_c=new_sump_temperature,
            caustic_loop=new_caustic,
            bleach_loop=new_bleach,
            makeup_loop=new_makeup,
            makeup_valve_closed=makeup_valve_closed,
        )
        # A sump that could not complete the step holds the whole plant: nothing advances by dt.
        new_state = unless_failed(sump.status, advanced, state)

        done = sump.status != AdvanceStatus.SUCCESS
        info: dict[str, jax.Array] = {
            "removal_efficiency": measured_removal_efficiency,
            "outlet_h2s_ppm": measured_outlet_h2s,
            "outlet_h2s_censored": outlet_censored,
            "removal_efficiency_censored": outlet_censored | inlet_analyzer.censored(measured_inlet_h2s),
            "inlet_h2s_ppm": measured_inlet_h2s,
            "true_inlet_h2s_ppm": h2s_ppm,
            "true_outlet_h2s_ppm": contactor_result.outlet_h2s_ppm,
            "true_removal_efficiency": contactor_result.removal_efficiency,
            "gas_flow": gas_flow,
            "gas_temperature_c": gas_temperature,
            "sump_temperature_c": new_sump_temperature,
            "true_ph": true_ph,
            "true_orp": true_orp,
            "ph_analyzer_a": ph_a,
            "ph_analyzer_b": ph_b,
            "ph_pv": sensed_ph,
            "orp_analyzer_a": orp_a,
            "orp_analyzer_b": orp_b,
            "orp_pv": sensed_orp,
            "true_level": true_level,
            "contactor_ph": contactor_ph,
            "absorbed_co2_mol_per_h": absorbed.co2_mol_per_h,
            "contactor_oxidant": contactor_oxidant,
            "contactor_alkalinity": contactor_alkalinity,
            "sensed_makeup_flow": sensed_makeup_flow,
            "caustic_pump": caustic_pump,
            "bleach_pump": bleach_pump,
            "caustic_flow": caustic_delivery.flow * (1000.0 / 60.0),
            "bleach_flow": bleach_delivery.flow * (1000.0 / 60.0),
            "makeup_valve_position": makeup_valve_position,
            "makeup_valve_closed": makeup_valve_closed,
            "makeup_flow": makeup_valve_delivery.flow,
            "caustic_setpoint": ph_sp,
            "bleach_setpoint": orp_sp,
            "makeup_setpoint": makeup_flow_sp,
            "sump_volume_overflow": sump_overflow,
            "integration_status": sump.status,
            "opex_rate": opex_rate,
            "opex_cost": opex_cost,
            "eff_penalty": eff_penalty,
            "effective_target_efficiency": effective_target,
        }
        for name, value in (
            ("caustic_pi", caustic_pi),
            ("bleach_pi", bleach_pi),
            ("makeup_pi", makeup_pi),
        ):
            if value is not None:
                info[name] = value

        return new_state, obs, reward, done, info

    def _build_obs(
        plant: H2SScrubberState,
        inlet_h2s: jax.Array,
        outlet_h2s: jax.Array,
        gas_flow: jax.Array,
        removal_eff: jax.Array,
    ) -> jax.Array:
        day_frac = diurnal_phase(plant.step_count, config.steps_per_day, steps_per_day)
        return jnp.array(
            [
                plant.caustic_loop.sensor.reading / ph_scale,  # sensed pH (normalised)
                plant.bleach_loop.sensor.reading / orp_scale,  # sensed ORP (normalised)
                config.sump_geometry.level_m(plant.sump.volume_m3) / level_scale,  # sump level (normalised)
                inlet_h2s / h2s_scale,  # inlet H₂S
                outlet_h2s / h2s_scale,  # outlet H₂S
                gas_flow / flow_scale,  # gas flow
                removal_eff,  # removal efficiency (0–1)
                plant.caustic_loop.actuator_output / config.caustic.controller.output_max,
                plant.bleach_loop.actuator_output / config.bleach.controller.output_max,
                plant.makeup_loop.sensor.reading / config.makeup.flow_max_l_per_min,
                plant.sump_temperature_c / 50.0,  # temperature (normalised)
                day_frac,  # diurnal phase
            ]
        )

    return reset, step
