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
from functools import cache, partial
from math import inf, isclose, isfinite, pi
from types import MappingProxyType

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.actuators.dosing_system import (
    SUPERVISORY,
    DosingSystemParams,
    DosingSystemState,
)
from process_control.actuators.dosing_system import reset as dosing_reset
from process_control.actuators.dosing_system import step as dosing_step
from process_control.chemistry.aqueous import WATER_AUTOIONIZATION
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.chemistry.speciation import hydroxide_mol_per_m3
from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K
from process_control.controllers.hysteresis import hysteresis_state
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.fields import CONTEXT_TEMPERATURE, Phase, PrescribedContext
from process_control.flowsheet import advance_unit
from process_control.integration_records import AdvanceStatus, unless_failed
from process_control.inventory import HoldupState, reconstruct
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
from process_control.scheduling import held_sample, periodic_event, sample_and_hold
from process_control.sensors.analyzer_range import AnalyzerRange
from process_control.sensors.redundant import SensorSelection, select_redundant_measurement
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step
from process_control.streams import Stream
from process_control.streams import mix as mix_streams
from process_control.units.free_chlorine_demand import FreeChlorineDemand, FreeChlorineDemandParams
from process_control.units.gas_liquid_contactor import (
    ContactorParams,
    GasInlet,
    co2_absorption_mol_per_h,
    compute_removal,
)
from process_control.units.holdup import HoldupParams, HoldupTolerance, VariableHoldup, holdup_policy, load_signal
from process_control.units.hydraulics import LevelGeometry, PrismaticGeometry, RectangularWeir
from process_control.units.hypochlorite_decay import HypochloriteDecay, HypochloriteDecayParams
from process_control.units.scrubber_liquid_chemistry import (
    LIQUID_BASIS,
    LIQUID_SCHEMA,
    caustic_stock,
    form,
    hypochlorite_stock,
    orp_mv,
    speciate,
)
from process_control.units.sulfide_oxidation import oxidation
from process_control.units.thiosulfate_oxidation import ThiosulfateOxidation, ThiosulfateOxidationParams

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
# Dry air near 15 C: molar mass 28.97 g/mol and cp 1.006 kJ/(kg K); liquid water 998 kg/m3 at 4.184 kJ/(kg K)
# (Engineering ToolBox, https://www.engineeringtoolbox.com/air-specific-heat-capacity-d_705.html).
_AIR_KG_PER_MOL = 0.02897
_WATER_G_PER_M3 = 1e6
_AIR_CP_J_PER_KG_K = 1006.0
_WATER_HEAT_CAPACITY_J_PER_M3_K = 998.0 * 4184.0
_H2S_G_PER_MOL = 34.08
# The contactor's enhancement constants are on an mg-NaOCl/L oxidant basis.
_NAOCL_G_PER_MOL = 74.44
_SULFIDE = LIQUID_SCHEMA.index("total_sulfide")
_THIOSULFATE = LIQUID_SCHEMA.index("thiosulfate")
_FREE_CHLORINE = LIQUID_SCHEMA.index("free_chlorine")
_CARBONATE = LIQUID_SCHEMA.index("total_carbonate")
_SODIUM = LIQUID_SCHEMA.index("sodium")
_NO_DECAY = HypochloriteDecayParams()
_NO_DEMAND = FreeChlorineDemandParams()
_NO_THIOSULFATE_OXIDATION = ThiosulfateOxidationParams()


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
    caustic_selector_mode: int = 32
    bleach_selector_mode: int = 32
    makeup_selector_mode: int = 32
    ph_analyzer_selection: SensorSelection = SensorSelection.AVERAGE
    orp_analyzer_selection: SensorSelection = SensorSelection.AVERAGE
    operator_ph_sp: float = 9.8
    operator_orp_sp: float = 670.0
    operator_makeup_flow_sp: float = 19.0

    # ── Action ranges (setpoint bounds) ───────────────────────────
    ph_sp_min: float = 9.4
    ph_sp_max: float = 10.0
    ph_sp_default: float = 9.8

    orp_sp_min: float = 650.0  # mV
    orp_sp_max: float = 750.0
    orp_sp_default: float = 700.0

    makeup_flow_sp_min: float = 10.0  # L/min
    makeup_flow_sp_max: float = 30.0
    makeup_flow_sp_default: float = 20.0

    # ── Caustic dosing loop (pH control) ──────────────────────────
    caustic_control_mode: int = SUPERVISORY
    caustic_pump_flow_l_per_h_per_rpm: tuple[float, float] = (1.008, 0.576)
    caustic_pump_device: str = "A"
    caustic_sensor_noise: float = 0.05
    caustic_sensor_t90: float = 1.1806753322569987  # old a=0.85 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.85)
    caustic_sensor_drift_std_per_sqrt_h: float = 0.0034641016151377543  # old sigma=0.001/step at dt=1/12 h: sigma/sqrt(dt)
    caustic_kp: float = 5.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # rpm per pH
    caustic_ki: float = 1.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # rpm per (pH·h)
    caustic_setpoint_weight: float = 1.0
    caustic_ff: float = 15.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # resting pump speed (rpm)
    caustic_pump_min: float = 0.0
    caustic_pump_max: float = 125.0  # rpm
    # A loop output below this speed stops the duty pump while the PI keeps running; it restarts at the same speed.
    caustic_pump_stop_rpm: float = 0.0
    # The plant's caustic output, like its bleach output, steps by several rpm in five minutes, so no ramp limit
    # applies unless one is configured.
    caustic_max_ramp: float = inf  # rpm per hour

    # ── Bleach dosing loop (ORP control) ──────────────────────────
    bleach_control_mode: int = SUPERVISORY
    bleach_pump_flow_l_per_h_per_rpm: tuple[float, float] = (1.632, 1.632)
    bleach_pump_device: str = "A"
    bleach_sensor_noise: float = 5.0  # mV
    bleach_sensor_t90: float = 0.859904263209681  # old a=0.8 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.8)
    bleach_sensor_drift_std_per_sqrt_h: float = 1.7320508075688772  # old sigma=0.5/step at dt=1/12 h: sigma/sqrt(dt)
    bleach_kp: float = 0.1 / _BLEACH_ML_PER_MIN_PER_RPM  # mV → rpm (small gain, ORP range is large)
    bleach_ki: float = 0.02 / _BLEACH_ML_PER_MIN_PER_RPM  # rpm per (mV·h)
    bleach_setpoint_weight: float = 1.0
    bleach_ff: float = 20.0 / _BLEACH_ML_PER_MIN_PER_RPM  # resting pump speed (rpm)
    bleach_pump_min: float = 0.0
    bleach_pump_max: float = 125.0  # rpm
    bleach_pump_stop_rpm: float = 0.0
    # Dosed hypochlorite reaches the mixed liquor through a first-order lag per step (dosing line, injection and
    # mixing), so a bleach change moves the ORP later than a pH change does.
    bleach_mixing_time_constant: float = 0.0  # h; zero means no mixing lag
    # A metering pump follows its speed command within a control period, and the plant's bleach output steps
    # by tens of rpm in five minutes, so no ramp limit applies unless one is configured.
    bleach_max_ramp: float = inf  # rpm per hour

    # ── Makeup flow loop (level control) ──────────────────────────
    makeup_control_mode: int = SUPERVISORY
    makeup_sensor_noise: float = 0.02  # L/min
    makeup_sensor_t90: float = 0.5379746863177401  # old a=0.7 every 1/12 h: T90 = -ln10*(1/12)h/ln(0.7)
    makeup_sensor_drift_std_per_sqrt_h: float = 0.0017320508075688772  # old sigma=0.0005/step at dt=1/12 h: sigma/sqrt(dt)
    makeup_kp: float = 5.0  # valve position % per (L/min)
    makeup_ki: float = 2.0  # valve position % per (L/min·h)
    makeup_ff: float = 47.5  # valve position % for nominal 19 L/min at the illustrative linear curve
    makeup_valve_min_position_pct: float = 0.0
    makeup_valve_max_position_pct: float = 100.0
    makeup_valve_position_knots_pct: tuple[float, ...] = (0.0, 100.0)
    makeup_valve_flow_knots_l_per_min: tuple[float, ...] = (0.0, 40.0)
    makeup_valve_close_level_mm: float = 695.0
    makeup_valve_reopen_level_mm: float = 600.0
    makeup_flow_max_l_per_min: float = 40.0
    makeup_max_ramp: float = 50.0  # valve position percent per hour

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
    hypochlorite_decay_per_h: float = 0.0
    hypochlorite_decay_activation_k: float = 0.0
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
    orp_offset_mv: float = -400.0
    orp_slope_factor: float = 1.0

    # ── Contactor ─────────────────────────────────────────────────
    contactor_ntu_ref: float = 3.0
    contactor_nominal_gas_flow: float = 500.0  # m³/h at which the contactor has contactor_ntu_ref transfer units
    contactor_gas_flow_exponent: float = -0.3
    contactor_liquid_flow_exponent: float = 0.3
    contactor_liquid_resistance: float = 0.5
    contactor_co2_liquid_film_m_per_s: float = 1e-4
    contactor_co2_transfer_m3_per_h: float = 720.0
    recirc_flow: float = 118.0  # m³/h, fixed recirculation rate

    # ── Gas source ────────────────────────────────────────────────
    mean_gas_flow: float = 500.0
    gas_flow_amplitude: float = 100.0
    min_gas_flow: float = 200.0
    max_gas_flow: float = 800.0
    mean_h2s_ppm: float = 50.0
    h2s_amplitude: float = 20.0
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


# ── Plant State ───────────────────────────────────────────────────────


@jax_dataclass
class H2SScrubberState:
    step_count: jax.Array
    supervisory_action: jax.Array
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
        caustic_pumps=running(config.caustic_pump_device),
        bleach_pumps=running(config.bleach_pump_device),
        modes=jnp.array([[config.caustic_selector_mode, config.bleach_selector_mode, config.makeup_selector_mode]], dtype=jnp.int32),
        local_setpoints=jnp.array([[config.operator_ph_sp, config.operator_orp_sp, config.operator_makeup_flow_sp]]),
        manual_outputs=jnp.array([[config.caustic_ff, config.bleach_ff, config.makeup_ff]]),
        contactor_ntu_scale=jnp.ones(1),
        caustic_setpoint_weight=jnp.array([config.caustic_setpoint_weight]),
        bleach_pump_flow_l_per_h_per_rpm=jnp.array([config.bleach_pump_flow_l_per_h_per_rpm]),
    )


# ── Benchmark Factory ─────────────────────────────────────────────────


def scrubber_sump_params(config: H2SScrubberConfig) -> HoldupParams:
    """Sump wet-domain floor, level geometry and overflow weir for a scrubber configuration."""
    return HoldupParams(
        v_min_m3=config.sump_geometry.volume_m3(config.sump_level_min_m),
        geometry=config.sump_geometry,
        weir=RectangularWeir(
            crest_m=config.sump_overflow_crest_m,
            # A vertical pipe inlet at low head behaves as a weir around its circumference.
            width_m=pi * config.sump_overflow_pipe_diameter_m,
            discharge_coefficient=config.sump_overflow_discharge_coefficient,
        ),
    )


def scrubber_liquid_params(config: H2SScrubberConfig) -> ScrubberLiquidParams:
    """Stock strengths and ORP calibration for a scrubber configuration."""
    return ScrubberLiquidParams(
        caustic_mass_fraction=config.caustic_mass_fraction,
        caustic_density_kg_per_l=config.caustic_density_kg_per_l,
        hypochlorite_available_cl2_g_per_l=config.hypochlorite_available_cl2_g_per_l,
        hypochlorite_density_kg_per_l=config.hypochlorite_density_kg_per_l,
        hypochlorite_excess_naoh_g_per_l=config.hypochlorite_excess_naoh_g_per_l,
        electrode=ElectrodeCalibration(config.orp_offset_mv, config.orp_slope_factor),
        hypochlorite_decay=HypochloriteDecayParams(config.hypochlorite_decay_per_h, config.hypochlorite_decay_activation_k),
        gas_oxidant_demand_mmol_per_m3=config.gas_oxidant_demand_mmol_per_m3,
        gas_oxidant_half_saturation_mol_per_m3=config.gas_oxidant_half_saturation_mol_per_m3,
        thiosulfate_oxidation=ThiosulfateOxidationParams(config.thiosulfate_oxidation_m3_per_mol_h),
        sulfide_retained_fraction=config.sulfide_retained_fraction,
        gas_humidity_gain_g_per_m3=config.gas_humidity_gain_g_per_m3,
    )


@cache
def scrubber_sump(sulfate_fraction: float):
    """The reactive sump unit for a sulfur oxidation split, with its integration policy."""
    unit = VariableHoldup(
        LIQUID_SCHEMA,
        ("makeup", "caustic", "bleach", "evaporation"),
        (),
        "overflow",
        sources=(HypochloriteDecay(), FreeChlorineDemand(), ThiosulfateOxidation()),
        chart=oxidation(sulfate_fraction),
        loads=("absorbed",),
        context=PrescribedContext(pressure_pa=_PRESSURE_PA),
    )
    # Float32 inventories of tens of mol cannot locate the oxidant/sulfide crossing to the default 1e-9 mol.
    return unit, holdup_policy(unit, HoldupTolerance(time_h=1e-6, amount=1e-5))


def absorbed_load(sulfide_mol_per_h: ArrayLike, co2_mol_per_h: ArrayLike, retained_fraction: ArrayLike):
    """The sump's absorbed load over `LIQUID_SCHEMA`: the retained share of sulfide as thiosulfate (two S each), the rest free."""
    return (
        jnp.zeros(len(LIQUID_SCHEMA.names))
        .at[_SULFIDE]
        .set((1.0 - retained_fraction) * sulfide_mol_per_h)
        .at[_THIOSULFATE]
        .set(retained_fraction * sulfide_mol_per_h / 2.0)
        .at[_CARBONATE]
        .set(co2_mol_per_h)
    )


def sump_concentrations(sump: HoldupState, sulfate_fraction: float):
    """Physical liquor concentrations (mol/m3 over `LIQUID_SCHEMA`) of a sump state."""
    return reconstruct(oxidation(sulfate_fraction), sump).concentrations


def liquor_readings(concentrations: jax.Array, temperature_c: jax.Array, liquid: ScrubberLiquidParams):
    """True pH and electrode ORP (mV) of a liquor."""
    temperature_k = temperature_c + 273.15
    speciation = speciate(concentrations, temperature_k)
    return speciation.ph, orp_mv(concentrations, speciation.ph, speciation.forms_mol_per_m3, temperature_k, liquid.electrode)


def initial_sump(config: H2SScrubberConfig, free_chlorine_mol_per_m3: float) -> HoldupState:
    """The configured initial liquor at the nominal level."""
    concentrations = {
        "sodium": free_chlorine_mol_per_m3 + config.sump_initial_chloride_mol_per_m3 + config.sump_initial_excess_base_mol_per_m3,
        "chloride": config.sump_initial_chloride_mol_per_m3,
        "free_chlorine": free_chlorine_mol_per_m3,
    }
    volume = config.sump_geometry.volume_m3(config.sump_nominal_level_m)
    amounts = jnp.array([concentrations.get(name, 0.0) for name in LIQUID_SCHEMA.names]) * volume
    return HoldupState(jnp.asarray(volume), oxidation(config.sulfate_fraction).coordinates(amounts))


@partial(jax.jit, static_argnames=("substeps", "sulfate_fraction"))
def advance_sump(
    sump: HoldupState,
    inlets: dict[str, Stream],
    absorbed_mol_per_h: jax.Array,
    temperature_c: jax.Array,
    params: HoldupParams,
    dt: jax.Array,
    substeps: int,
    sulfate_fraction: float,
    decay: HypochloriteDecayParams = _NO_DECAY,
    demand: FreeChlorineDemandParams = _NO_DEMAND,
    thiosulfate: ThiosulfateOxidationParams = _NO_THIOSULFATE_OXIDATION,
):
    """Advance the sump over dt with its inlets, absorbed gas load, temperature and oxidant sinks held constant."""
    inputs = {
        CONTEXT_TEMPERATURE: temperature_c + 273.15,
        load_signal("absorbed"): absorbed_mol_per_h,
        **decay.signals(),
        **demand.signals(),
        **thiosulfate.signals(),
    }
    unit, policy = scrubber_sump(sulfate_fraction)
    return advance_unit(unit, sump, inlets, inputs, params, dt, substeps, policy)


def scrubber_dynamic_params(config: H2SScrubberConfig) -> H2SDynamicParams:
    """The calibratable parameters a scrubber configuration sets, as the traced pytree `reset`/`step` accept."""
    contactor_params = ContactorParams(
        ntu_ref=config.contactor_ntu_ref,
        nominal_gas_flow=config.contactor_nominal_gas_flow,
        gas_flow_exponent=config.contactor_gas_flow_exponent,
        liquid_flow_exponent=config.contactor_liquid_flow_exponent,
        liquid_resistance=config.contactor_liquid_resistance,
        co2_liquid_film_m_per_s=config.contactor_co2_liquid_film_m_per_s,
        co2_transfer_m3_per_h=config.contactor_co2_transfer_m3_per_h,
    )

    caustic_params = DosingSystemParams(
        control_mode=config.caustic_control_mode,
        base_setpoint=config.ph_sp_default,
        sensor_noise_std=0.0,
        sensor_t90=0.0,
        sensor_drift_std_per_sqrt_h=0.0,
        kp=config.caustic_kp,
        ki=config.caustic_ki,
        setpoint_weight=config.caustic_setpoint_weight,
        ff=config.caustic_ff,
        output_min=config.caustic_pump_min,
        output_max=config.caustic_pump_max,
        max_ramp_up=config.caustic_max_ramp,
        max_ramp_down=config.caustic_max_ramp,
    )

    bleach_params = DosingSystemParams(
        control_mode=config.bleach_control_mode,
        base_setpoint=config.orp_sp_default,
        sensor_noise_std=0.0,
        sensor_t90=0.0,
        sensor_drift_std_per_sqrt_h=0.0,
        kp=config.bleach_kp,
        ki=config.bleach_ki,
        setpoint_weight=config.bleach_setpoint_weight,
        ff=config.bleach_ff,
        output_min=config.bleach_pump_min,
        output_max=config.bleach_pump_max,
        max_ramp_up=config.bleach_max_ramp,
        max_ramp_down=config.bleach_max_ramp,
    )

    makeup_params = DosingSystemParams(
        control_mode=config.makeup_control_mode,
        base_setpoint=config.makeup_flow_sp_default,
        sensor_noise_std=config.makeup_sensor_noise,
        sensor_t90=config.makeup_sensor_t90,
        sensor_drift_std_per_sqrt_h=config.makeup_sensor_drift_std_per_sqrt_h,
        kp=config.makeup_kp,
        ki=config.makeup_ki,
        ff=config.makeup_ff,
        output_min=config.makeup_valve_min_position_pct,
        output_max=config.makeup_valve_max_position_pct,
        max_ramp_up=config.makeup_max_ramp,
        max_ramp_down=config.makeup_max_ramp,
    )

    return H2SDynamicParams(
        sump=scrubber_sump_params(config),
        liquid=scrubber_liquid_params(config),
        contactor=contactor_params,
        caustic=caustic_params,
        bleach=bleach_params,
        makeup=makeup_params,
    )


def _relaxation_average(relaxation: jax.Array):
    """Mean over a step of a load decaying as exp(-relaxation t/dt), relative to its initial value."""
    return jnp.where(relaxation > 1e-6, -jnp.expm1(-relaxation) / jnp.maximum(relaxation, 1e-6), 1.0)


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
    if config.caustic_pump_device not in _PUMP_DEVICE_NAMES or config.bleach_pump_device not in _PUMP_DEVICE_NAMES:
        raise ValueError("selected chemical pump must be A or B")
    pump_rates = (*config.caustic_pump_flow_l_per_h_per_rpm, *config.bleach_pump_flow_l_per_h_per_rpm)
    if len(config.caustic_pump_flow_l_per_h_per_rpm) != 2 or len(config.bleach_pump_flow_l_per_h_per_rpm) != 2:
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
        not isfinite(config.makeup_valve_reopen_level_mm)
        or not isfinite(config.makeup_valve_close_level_mm)
        or config.makeup_valve_reopen_level_mm >= config.makeup_valve_close_level_mm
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
        command_knots=jnp.array([[0.0, config.caustic_pump_max], [0.0, config.caustic_pump_max]]),
        flow_knots=jnp.array(
            [
                [0.0, config.caustic_pump_max * rate]
                for rate in config.caustic_pump_flow_l_per_h_per_rpm
            ]
        ),
        min_command=jnp.array([config.caustic_pump_min, config.caustic_pump_min]),
        max_command=jnp.array([config.caustic_pump_max, config.caustic_pump_max]),
        command_unit="rpm",
        flow_unit="L/h",
    )
    bleach_pump_model = CalibratedFlowActuator(
        names=_PUMP_DEVICE_NAMES,
        command_knots=jnp.array([[0.0, config.bleach_pump_max], [0.0, config.bleach_pump_max]]),
        flow_knots=jnp.array(
            [
                [0.0, config.bleach_pump_max * rate]
                for rate in config.bleach_pump_flow_l_per_h_per_rpm
            ]
        ),
        min_command=jnp.array([config.bleach_pump_min, config.bleach_pump_min]),
        max_command=jnp.array([config.bleach_pump_max, config.bleach_pump_max]),
        command_unit="rpm",
        flow_unit="L/h",
    )
    makeup_valve_model = CalibratedFlowActuator(
        names=("makeup",),
        command_knots=jnp.array([config.makeup_valve_position_knots_pct]),
        flow_knots=jnp.array([config.makeup_valve_flow_knots_l_per_min]),
        min_command=jnp.array([config.makeup_valve_min_position_pct]),
        max_command=jnp.array([config.makeup_valve_max_position_pct]),
        command_unit="%",
        flow_unit="L/min",
    )

    # Build sub-module params
    gas_params = GasSourceParams(
        mean_gas_flow=config.mean_gas_flow,
        gas_flow_amplitude=config.gas_flow_amplitude,
        min_gas_flow=config.min_gas_flow,
        max_gas_flow=config.max_gas_flow,
        mean_h2s_ppm=config.mean_h2s_ppm,
        h2s_amplitude=config.h2s_amplitude,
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
    ph_scale = jnp.array(config.ph_sp_max - config.ph_sp_min)
    orp_scale = jnp.array(config.orp_sp_max - config.orp_sp_min)
    level_scale = jnp.array(config.sump_level_max_m)
    h2s_scale = jnp.array(config.mean_h2s_ppm * 2.0)
    flow_scale = jnp.array(config.mean_gas_flow)
    steps_per_day = jnp.array(config.steps_per_day, dtype=jnp.float32)
    ph_sensor_params = SensorParams(
        sensor_class=SensorClass(t90=config.caustic_sensor_t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.caustic_sensor_noise,
        drift_std_per_sqrt_h=config.caustic_sensor_drift_std_per_sqrt_h,
        noise_period=config.dt,
    )
    orp_sensor_params = SensorParams(
        sensor_class=SensorClass(t90=config.bleach_sensor_t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=config.bleach_sensor_noise,
        drift_std_per_sqrt_h=config.bleach_sensor_drift_std_per_sqrt_h,
        noise_period=config.dt,
    )

    def reset(
        rng_key: jax.Array,
        dynamic: H2SDynamicParams = default_dynamic,
    ) -> tuple[H2SScrubberState, jax.Array]:
        k1, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(rng_key, 8)

        gas_state = gas_reset(k1)
        sump_state = initial_sump(config, config.sump_initial_free_chlorine_mol_per_m3 * scenario.load_shift_multiplier)
        sump_temperature = jnp.array(config.sump_initial_temperature_c)
        init_ph, init_orp = liquor_readings(sump_concentrations(sump_state, config.sulfate_fraction), sump_temperature, dynamic.liquid)
        caustic_state = dosing_reset(
            init_ph,
            dynamic.caustic.ff,
            k3,
            dynamic.caustic,
        )
        bleach_state = dosing_reset(
            init_orp,
            dynamic.bleach.ff,
            k4,
            dynamic.bleach,
        )
        makeup_valve_closed = jnp.asarray(
            config.sump_nominal_level_m * 1000.0 >= config.makeup_valve_close_level_mm
        )
        makeup_initial_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            dynamic.makeup.ff,
        )
        makeup_initial_flow = makeup_valve_model.deliver(makeup_initial_position, 0).flow
        makeup_state = dosing_reset(
            makeup_initial_flow,
            makeup_initial_position,
            k5,
            dynamic.makeup,
        )

        plant = H2SScrubberState(
            step_count=jnp.array(0, dtype=jnp.int32),
            supervisory_action=jnp.array(
                [config.ph_sp_default, config.orp_sp_default, config.makeup_flow_sp_default]
            ),
            ph_analyzer_a=sensor_reset(init_ph, ph_sensor_params, k6),
            ph_analyzer_b=sensor_reset(init_ph, ph_sensor_params, k7),
            orp_analyzer_a=sensor_reset(init_orp, orp_sensor_params, k8),
            orp_analyzer_b=sensor_reset(init_orp, orp_sensor_params, k9),
            mixed_bleach_flow=bleach_pump_model.deliver(dynamic.bleach.ff, 0).flow,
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
        k_gas, k_caustic, k_bleach, k_makeup = jax.random.split(rng_key, 8)[:4]

        running = held_sample(plant_operation, state.step_count)
        supervisor_due = periodic_event(state.step_count, supervisory_period_steps)
        held_action = sample_and_hold(state.supervisory_action, action, supervisor_due)
        ph_sp, orp_sp, makeup_flow_sp = config.loop_modes.setpoint(running.modes, held_action, running.local_setpoints)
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
        true_ph, true_orp = liquor_readings(liquor, state.sump_temperature_c, dynamic.liquid)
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
            config.makeup_valve_reopen_level_mm,
            config.makeup_valve_close_level_mm,
        )
        true_makeup_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            state.makeup_loop.actuator_output,
        )
        true_makeup_flow = makeup_valve_model.deliver(true_makeup_position, 0).flow

        new_caustic, sensed_ph, caustic_pump, caustic_pi = dosing_step(
            state.caustic_loop,
            ph_sp,
            true_ph,
            replace(dynamic.caustic, setpoint_weight=running.caustic_setpoint_weight),
            dt,
            k_caustic,
            measured_pv=sensed_ph,
            manual=caustic_manual,
            manual_output=caustic_manual_output,
        )
        new_bleach, sensed_orp, bleach_pump, bleach_pi = dosing_step(
            state.bleach_loop,
            orp_sp,
            true_orp,
            dynamic.bleach,
            dt,
            k_bleach,
            measured_pv=sensed_orp,
            manual=bleach_manual,
            manual_output=bleach_manual_output,
        )
        new_makeup, sensed_makeup_flow, makeup_valve_position, makeup_pi = dosing_step(
            state.makeup_loop,
            makeup_flow_sp,
            true_makeup_flow,
            dynamic.makeup,
            dt,
            k_makeup,
            manual=makeup_manual,
            manual_output=makeup_manual_output,
        )
        makeup_valve_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            makeup_valve_position,
        )
        makeup_valve_delivery = makeup_valve_model.deliver(makeup_valve_position, 0)
        makeup_valve_position = makeup_valve_delivery.realized_command
        new_makeup = replace(new_makeup, actuator_output=makeup_valve_position)

        caustic_running = caustic_on & (caustic_pump >= config.caustic_pump_stop_rpm)
        bleach_running = bleach_on & (bleach_pump >= config.bleach_pump_stop_rpm)
        caustic_delivery = caustic_pump_model.deliver(caustic_pump, jnp.argmax(running.caustic_pumps), caustic_running)
        bleach_rates = running.bleach_pump_flow_l_per_h_per_rpm
        bleach_curves = replace(bleach_pump_model, flow_knots=jnp.stack([jnp.zeros(2), config.bleach_pump_max * bleach_rates], axis=1))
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
        contactor_stream = mix_streams(
            recirculation_stream, caustic_stream, bleach_stream, temperature_k=liquid_temperature_k, pressure_pa=pressure_pa
        )
        contactor_liquor = oxidation(config.sulfate_fraction).transform_amounts(contactor_stream.components)[0]
        contactor_speciation = speciate(contactor_liquor, liquid_temperature_k)
        contactor_ph = contactor_speciation.ph
        water_log_kw = WATER_AUTOIONIZATION.evaluate(liquid_temperature_k).value
        contactor_hydroxide = hydroxide_mol_per_m3(contactor_ph, water_log_kw)
        contactor_oxidant = contactor_liquor[_FREE_CHLORINE] * _NAOCL_G_PER_MOL
        contactor_alkalinity = LIQUID_BASIS.strong_charge(contactor_liquor)
        gas_inlet = GasInlet(gas_flow=gas_flow, h2s_ppm=h2s_ppm, temperature=gas_temperature)
        contactor_result = compute_removal(
            gas_inlet,
            oxidant=contactor_oxidant,
            alkalinity=contactor_alkalinity,
            recirc_flow=contactor_stream.flow,
            ph=contactor_ph,
            sulfide=contactor_liquor[_SULFIDE] * _H2S_G_PER_MOL,
            params=replace(dynamic.contactor, ntu_ref=dynamic.contactor.ntu_ref * running.contactor_ntu_scale),
        )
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
        makeup_stream = Stream(
            makeup_valve_delivery.flow * (60.0 / 1000.0),
            jnp.zeros(len(LIQUID_SCHEMA.names)).at[_SODIUM].set(makeup_alkalinity).at[_CARBONATE].set(makeup_alkalinity),
            liquid_temperature_k,
            pressure_pa,
            LIQUID_SCHEMA,
            Phase.LIQUID,
        )
        evaporation_stream = Stream(
            -gas_flow * dynamic.liquid.gas_humidity_gain_g_per_m3 / _WATER_G_PER_M3,
            jnp.zeros(len(LIQUID_SCHEMA.names)),
            liquid_temperature_k,
            pressure_pa,
            LIQUID_SCHEMA,
            Phase.LIQUID,
        )
        # Each load is held over dt while the column drives the sump toward equilibrium with the gas at
        # equilibration_flow / V per hour; averaging over that relaxation keeps stripping within the sump's inventory.
        sulfide_load = contactor_result.sulfide_load * _relaxation_average(contactor_result.equilibration_flow / state.sump.volume_m3 * dt)
        co2_inputs = (gas_flow, inlet_co2_ppm, contactor_hydroxide)
        unbacked_co2 = co2_absorption_mol_per_h(*co2_inputs, jnp.zeros(()), gas_temperature, dynamic.contactor)
        dissolved_co2 = form(contactor_speciation.forms_mol_per_m3, "CO2_star")
        backed_co2 = co2_absorption_mol_per_h(*co2_inputs, dissolved_co2, gas_temperature, dynamic.contactor)
        # Back-pressure is linear in the liquor's carbonate, so its equilibration flow is the uptake it cancels per unit of
        # carbonate. Taken as a slope per unit CO2(aq), not a difference of uptakes, which cancels to noise near no carbonate.
        cancelled_per_co2 = unbacked_co2 - co2_absorption_mol_per_h(*co2_inputs, jnp.ones(()), gas_temperature, dynamic.contactor)
        co2_equilibration_flow = cancelled_per_co2 * dissolved_co2 / jnp.maximum(contactor_liquor[_CARBONATE], 1e-12)
        absorbed_co2 = backed_co2 * _relaxation_average(co2_equilibration_flow / state.sump.volume_m3 * dt)
        absorbed = absorbed_load(sulfide_load * 60.0 / 1000.0 / _H2S_G_PER_MOL, absorbed_co2, dynamic.liquid.sulfide_retained_fraction)
        sump = advance_sump(
            state.sump,
            {"makeup": makeup_stream, "caustic": caustic_stream, "bleach": bleach_stream, "evaporation": evaporation_stream},
            absorbed,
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
        # The gas leaves at the liquor's temperature, so the sump relaxes toward the gas at its sensible heat capacity flow.
        gas_heat_flow = gas_flow * _PRESSURE_PA * _AIR_KG_PER_MOL / (GAS_CONSTANT_J_PER_MOL_K * (gas_temperature + 273.15)) * _AIR_CP_J_PER_KG_K
        heat_decay = jnp.exp(-gas_heat_flow / (state.sump.volume_m3 * _WATER_HEAT_CAPACITY_J_PER_M3_K) * dt)
        new_sump_temperature = gas_temperature + (state.sump_temperature_c - gas_temperature) * heat_decay
        inflow_m3 = (makeup_stream.flow + caustic_stream.flow + bleach_stream.flow + evaporation_stream.flow) * dt
        sump_overflow = jnp.maximum(state.sump.volume_m3 + inflow_m3 - new_sump.volume_m3, 0.0)

        # ── 6. Observation ────────────────────────────────────────
        obs = _build_obs(
            H2SScrubberState(
                step_count=state.step_count + 1,
                supervisory_action=held_action,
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
            supervisory_action=held_action,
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
            "absorbed_co2_mol_per_h": absorbed_co2,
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
            "caustic_pi": caustic_pi,
            "bleach_pi": bleach_pi,
            "makeup_pi": makeup_pi,
            "sump_volume_overflow": sump_overflow,
            "integration_status": sump.status,
            "opex_rate": opex_rate,
            "opex_cost": opex_cost,
            "eff_penalty": eff_penalty,
            "effective_target_efficiency": effective_target,
        }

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
                plant.caustic_loop.actuator_output / config.caustic_pump_max,
                plant.bleach_loop.actuator_output / config.bleach_pump_max,
                plant.makeup_loop.sensor.reading / config.makeup_flow_max_l_per_min,
                plant.sump_temperature_c / 50.0,  # temperature (normalised)
                day_frac,  # diurnal phase
            ]
        )

    return reset, step
