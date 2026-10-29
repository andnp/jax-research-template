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
from math import isclose, isfinite, pi
from types import MappingProxyType

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.calibrated_flow import CalibratedFlowActuator
from process_control.actuators.dosing_system import (
    SUPERVISORY,
    DosingSystemParams,
    DosingSystemState,
)
from process_control.actuators.dosing_system import reset as dosing_reset
from process_control.actuators.dosing_system import step as dosing_step
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.controllers.cascade_selector import select_cascade_setpoint
from process_control.controllers.hysteresis import hysteresis_state
from process_control.fields import Phase
from process_control.integration_records import AdvanceStatus, unless_failed
from process_control.scenarios.gas_source import (
    GasSourceParams,
    GasSourceState,
    GasSourceTrajectory,
    trajectory_step,
)
from process_control.scenarios.gas_source import reset as gas_reset
from process_control.scenarios.gas_source import step as gas_step
from process_control.scheduling import periodic_event, sample_and_hold
from process_control.sensors.lagged import LaggedSensorParams, LaggedSensorState
from process_control.sensors.lagged import reset as sensor_reset
from process_control.sensors.lagged import step as sensor_step
from process_control.sensors.redundant import SensorSelection, select_redundant_measurement
from process_control.streams import Stream
from process_control.streams import mix as mix_streams
from process_control.units.gas_liquid_contactor import (
    ContactorParams,
    GasInlet,
    compute_removal,
)
from process_control.units.hydraulics import LevelGeometry, PrismaticGeometry, RectangularWeir
from process_control.units.scrubber_sump import (
    ScrubberSumpParams,
    ScrubberSumpState,
    SumpInputs,
    compute_orp,
    compute_ph,
)
from process_control.units.scrubber_sump import step as sump_step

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
_H2S_LIQUID_SCHEMA = ComponentSchema(
    names=("oxidant", "alkalinity", "sulfide"),
    particulate=(False, False, False),
    tss_factor=(0.0, 0.0, 0.0),
    bases=(
        ComponentBasis("mg/L", Quantity.PROXY, "NaOCl equivalent"),
        ComponentBasis("meq/L", Quantity.EQUIVALENT, "OH- equivalent"),
        ComponentBasis("mg/L", Quantity.PROXY, "H2S equivalent"),
    ),
)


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
    operator_mode_value: int = 16
    agent_mode_value: int = 32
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
    caustic_sensor_lag: float = 0.85
    caustic_sensor_drift: float = 0.001
    caustic_kp: float = 5.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # rpm per pH
    caustic_ki: float = 1.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # rpm per (pH·h)
    caustic_ff: float = 15.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # resting pump speed (rpm)
    caustic_pump_min: float = 0.0
    caustic_pump_max: float = 125.0  # rpm
    caustic_max_integral: float = 100.0
    caustic_max_ramp: float = 30.0 / _CAUSTIC_ML_PER_MIN_PER_RPM  # rpm per hour

    # ── Bleach dosing loop (ORP control) ──────────────────────────
    bleach_control_mode: int = SUPERVISORY
    bleach_pump_flow_l_per_h_per_rpm: tuple[float, float] = (1.632, 1.632)
    bleach_pump_device: str = "A"
    bleach_sensor_noise: float = 5.0  # mV
    bleach_sensor_lag: float = 0.80
    bleach_sensor_drift: float = 0.5
    bleach_kp: float = 0.1 / _BLEACH_ML_PER_MIN_PER_RPM  # mV → rpm (small gain, ORP range is large)
    bleach_ki: float = 0.02 / _BLEACH_ML_PER_MIN_PER_RPM  # rpm per (mV·h)
    bleach_ff: float = 20.0 / _BLEACH_ML_PER_MIN_PER_RPM  # resting pump speed (rpm)
    bleach_pump_min: float = 0.0
    bleach_pump_max: float = 125.0  # rpm
    bleach_max_integral: float = 3000.0
    bleach_max_ramp: float = 40.0 / _BLEACH_ML_PER_MIN_PER_RPM  # rpm per hour

    # ── Makeup flow loop (level control) ──────────────────────────
    makeup_control_mode: int = SUPERVISORY
    makeup_sensor_noise: float = 0.02  # L/min
    makeup_sensor_lag: float = 0.7
    makeup_sensor_drift: float = 0.0005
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
    makeup_max_integral: float = 55.0
    makeup_max_ramp: float = 50.0  # valve position percent per hour

    # ── Sump chemistry ────────────────────────────────────────────
    sump_geometry: LevelGeometry = PrismaticGeometry(area_m2=pi * 2.896**2 / 4.0)  # sump integral to a 2.896 m tower
    sump_level_min_m: float = 0.05  # numerical floor; the level gauge spans 0–0.7 m
    sump_level_max_m: float = 0.7
    sump_nominal_level_m: float = 0.595
    sump_overflow_crest_m: float = 0.585  # puts the head near 1 cm at 23 L/min makeup
    sump_overflow_pipe_diameter_m: float = 0.075
    sump_overflow_discharge_coefficient: float = 0.6
    sump_bleach_yield: float = 150.0
    sump_initial_oxidant: float = 200.0
    sump_initial_alkalinity: float = 20.0
    sump_oxidation_rate: float = 0.5
    # See ScrubberSumpParams.alkalinity_consumption / .caustic_yield for the
    # sourced derivations of these two values (H2S+OH- stoichiometry; 50%
    # NaOH normality) — kept in sync here rather than left at the unit's
    # since-corrected old defaults (0.1 meq/mg and 0.5 respectively).
    sump_alkalinity_consumption: float = 0.0293
    sump_caustic_yield: float = 0.019
    sump_ph_amplitude: float = 4.0
    sump_orp_ph_slope: float = 59.2

    # ── Contactor ─────────────────────────────────────────────────
    contactor_ntu_ref: float = 3.0
    contactor_gas_flow_exponent: float = -0.3
    contactor_liquid_flow_exponent: float = 0.3
    contactor_liquid_resistance: float = 0.5
    recirc_flow: float = 118.0  # m³/h, fixed recirculation rate

    # ── Gas source ────────────────────────────────────────────────
    mean_gas_flow: float = 500.0
    gas_flow_amplitude: float = 100.0
    mean_h2s_ppm: float = 50.0
    h2s_amplitude: float = 20.0
    synthetic_gas_temperature_c: float = 25.0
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
    operator_setpoints: jax.Array
    selector_modes: jax.Array
    ph_analyzer_a: LaggedSensorState
    ph_analyzer_b: LaggedSensorState
    orp_analyzer_a: LaggedSensorState
    orp_analyzer_b: LaggedSensorState
    gas_source: GasSourceState
    sump: ScrubberSumpState
    caustic_loop: DosingSystemState
    bleach_loop: DosingSystemState
    makeup_loop: DosingSystemState
    makeup_valve_closed: jax.Array


@jax_dataclass
class H2SDynamicParams:
    """The subset of H2SScrubberConfig calibration can vary, bundled as one pytree.

    Passing this explicitly to `reset`/`step` (instead of relying on the
    values `make_h2s_scrubber_benchmark` closed over from `config`) lets a
    caller that varies these values across many calls — e.g. a calibration
    loop — JIT-compile `reset`/`step` once and reuse that compilation, rather
    than rebuilding the benchmark (and retracing from scratch) on every call.
    """

    sump: ScrubberSumpParams
    contactor: ContactorParams
    caustic: DosingSystemParams
    bleach: DosingSystemParams
    makeup: DosingSystemParams
    ph_amplitude: jax.Array


# ── Benchmark Factory ─────────────────────────────────────────────────


def scrubber_sump_params(config: H2SScrubberConfig) -> ScrubberSumpParams:
    """Sump geometry, overflow and chemistry parameters for a scrubber configuration."""
    return ScrubberSumpParams(
        geometry=config.sump_geometry,
        level_min_m=config.sump_level_min_m,
        level_max_m=config.sump_level_max_m,
        nominal_level_m=config.sump_nominal_level_m,
        overflow_weir=RectangularWeir(
            crest_m=config.sump_overflow_crest_m,
            # A vertical pipe inlet at low head behaves as a weir around its circumference.
            width_m=pi * config.sump_overflow_pipe_diameter_m,
            discharge_coefficient=config.sump_overflow_discharge_coefficient,
        ),
        bleach_yield=config.sump_bleach_yield,
        oxidation_rate=config.sump_oxidation_rate,
        alkalinity_consumption=config.sump_alkalinity_consumption,
        caustic_yield=config.sump_caustic_yield,
        orp_ph_slope=config.sump_orp_ph_slope,
    )


def make_h2s_scrubber_benchmark(
    config: H2SScrubberConfig,
    gas_trajectory: GasSourceTrajectory | None = None,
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
    if config.operator_mode_value == config.agent_mode_value:
        raise ValueError("operator and agent mode values must differ")
    if config.caustic_pump_device not in _PUMP_DEVICE_NAMES or config.bleach_pump_device not in _PUMP_DEVICE_NAMES:
        raise ValueError("selected chemical pump must be A or B")
    pump_rates = (*config.caustic_pump_flow_l_per_h_per_rpm, *config.bleach_pump_flow_l_per_h_per_rpm)
    if len(config.caustic_pump_flow_l_per_h_per_rpm) != 2 or len(config.bleach_pump_flow_l_per_h_per_rpm) != 2:
        raise ValueError("chemical pump curves must define A and B flow rates")
    if any(not isfinite(rate) or rate <= 0.0 for rate in pump_rates):
        raise ValueError("chemical pump flow rates must be finite and positive")
    analyzer_ranges = (
        (config.inlet_h2s_analyzer_min_ppm, config.inlet_h2s_analyzer_max_ppm),
        (config.outlet_h2s_analyzer_min_ppm, config.outlet_h2s_analyzer_max_ppm),
    )
    if any(not isfinite(low) or not isfinite(high) or low >= high for low, high in analyzer_ranges):
        raise ValueError("H₂S analyzer ranges must be finite and increasing")
    if (
        not isfinite(config.makeup_valve_reopen_level_mm)
        or not isfinite(config.makeup_valve_close_level_mm)
        or config.makeup_valve_reopen_level_mm >= config.makeup_valve_close_level_mm
    ):
        raise ValueError("makeup valve level thresholds must be finite and increasing")
    if any(
        mode not in (config.operator_mode_value, config.agent_mode_value)
        for mode in (
            config.caustic_selector_mode,
            config.bleach_selector_mode,
            config.makeup_selector_mode,
        )
    ):
        raise ValueError("selector modes must choose operator or agent setpoints")

    scenario = H2S_SCENARIO_CONTRACTS[config.scenario]
    dt = jnp.array(config.dt)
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
        mean_h2s_ppm=config.mean_h2s_ppm,
        h2s_amplitude=config.h2s_amplitude,
        steps_per_day=config.steps_per_day,
        load_shift_step=scenario.load_shift_step,
        load_shift_multiplier=scenario.load_shift_multiplier,
    )

    sump_params = scrubber_sump_params(config)

    contactor_params = ContactorParams(
        ntu_ref=config.contactor_ntu_ref,
        gas_flow_exponent=config.contactor_gas_flow_exponent,
        liquid_flow_exponent=config.contactor_liquid_flow_exponent,
        liquid_resistance=config.contactor_liquid_resistance,
    )

    caustic_params = DosingSystemParams(
        control_mode=config.caustic_control_mode,
        base_setpoint=config.ph_sp_default,
        sensor_noise_std=0.0,
        sensor_lag=0.0,
        sensor_drift_rate=0.0,
        kp=config.caustic_kp,
        ki=config.caustic_ki,
        ff=config.caustic_ff,
        output_min=config.caustic_pump_min,
        output_max=config.caustic_pump_max,
        max_integral=config.caustic_max_integral,
        max_ramp_up=config.caustic_max_ramp,
        max_ramp_down=config.caustic_max_ramp,
    )

    bleach_params = DosingSystemParams(
        control_mode=config.bleach_control_mode,
        base_setpoint=config.orp_sp_default,
        sensor_noise_std=0.0,
        sensor_lag=0.0,
        sensor_drift_rate=0.0,
        kp=config.bleach_kp,
        ki=config.bleach_ki,
        ff=config.bleach_ff,
        output_min=config.bleach_pump_min,
        output_max=config.bleach_pump_max,
        max_integral=config.bleach_max_integral,
        max_ramp_up=config.bleach_max_ramp,
        max_ramp_down=config.bleach_max_ramp,
    )

    makeup_params = DosingSystemParams(
        control_mode=config.makeup_control_mode,
        base_setpoint=config.makeup_flow_sp_default,
        sensor_noise_std=config.makeup_sensor_noise,
        sensor_lag=config.makeup_sensor_lag,
        sensor_drift_rate=config.makeup_sensor_drift,
        kp=config.makeup_kp,
        ki=config.makeup_ki,
        ff=config.makeup_ff,
        output_min=config.makeup_valve_min_position_pct,
        output_max=config.makeup_valve_max_position_pct,
        max_integral=config.makeup_max_integral,
        max_ramp_up=config.makeup_max_ramp,
        max_ramp_down=config.makeup_max_ramp,
    )

    default_dynamic = H2SDynamicParams(
        sump=sump_params,
        contactor=contactor_params,
        caustic=caustic_params,
        bleach=bleach_params,
        makeup=makeup_params,
        ph_amplitude=jnp.array(config.sump_ph_amplitude),
    )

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
    ph_sensor_params = LaggedSensorParams(
        noise_std=config.caustic_sensor_noise,
        lag_coefficient=config.caustic_sensor_lag,
        drift_rate=config.caustic_sensor_drift,
    )
    orp_sensor_params = LaggedSensorParams(
        noise_std=config.bleach_sensor_noise,
        lag_coefficient=config.bleach_sensor_lag,
        drift_rate=config.bleach_sensor_drift,
    )

    def reset(
        rng_key: jax.Array,
        dynamic: H2SDynamicParams = default_dynamic,
    ) -> tuple[H2SScrubberState, jax.Array]:
        k1, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(rng_key, 8)

        gas_state = gas_reset(k1)
        sump_state = ScrubberSumpState.create(
            oxidant=config.sump_initial_oxidant * scenario.load_shift_multiplier,
            alkalinity=config.sump_initial_alkalinity,
            volume=config.sump_geometry.volume_m3(config.sump_nominal_level_m),
        )
        init_ph = compute_ph(sump_state, dynamic.ph_amplitude)
        init_orp = compute_orp(sump_state, init_ph, dynamic.sump)
        caustic_state = dosing_reset(
            init_ph,
            dynamic.caustic.ff,
            k3,
        )
        bleach_state = dosing_reset(
            init_orp,
            dynamic.bleach.ff,
            k4,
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
        )

        plant = H2SScrubberState(
            step_count=jnp.array(0, dtype=jnp.int32),
            supervisory_action=jnp.array(
                [config.ph_sp_default, config.orp_sp_default, config.makeup_flow_sp_default]
            ),
            operator_setpoints=jnp.array(
                [config.operator_ph_sp, config.operator_orp_sp, config.operator_makeup_flow_sp]
            ),
            selector_modes=jnp.array(
                [config.caustic_selector_mode, config.bleach_selector_mode, config.makeup_selector_mode],
                dtype=jnp.int32,
            ),
            ph_analyzer_a=sensor_reset(init_ph, k6),
            ph_analyzer_b=sensor_reset(init_ph, k7),
            orp_analyzer_a=sensor_reset(init_orp, k8),
            orp_analyzer_b=sensor_reset(init_orp, k9),
            gas_source=gas_state,
            sump=sump_state,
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
        k_gas, k_caustic, k_bleach, k_makeup, k_ph_a, k_ph_b, k_orp_a, k_orp_b = jax.random.split(rng_key, 8)

        supervisor_due = periodic_event(state.step_count, supervisory_period_steps)
        held_action = sample_and_hold(state.supervisory_action, action, supervisor_due)
        active_setpoints = select_cascade_setpoint(
            state.operator_setpoints,
            held_action,
            state.selector_modes,
            config.operator_mode_value,
            config.agent_mode_value,
        )
        ph_sp, orp_sp, makeup_flow_sp = active_setpoints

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
        true_ph = compute_ph(state.sump, dynamic.ph_amplitude)
        true_orp = compute_orp(state.sump, true_ph, dynamic.sump)
        new_ph_a, ph_a = sensor_step(state.ph_analyzer_a, true_ph, ph_sensor_params, k_ph_a)
        new_ph_b, ph_b = sensor_step(state.ph_analyzer_b, true_ph, ph_sensor_params, k_ph_b)
        new_orp_a, orp_a = sensor_step(state.orp_analyzer_a, true_orp, orp_sensor_params, k_orp_a)
        new_orp_b, orp_b = sensor_step(state.orp_analyzer_b, true_orp, orp_sensor_params, k_orp_b)
        sensed_ph = select_redundant_measurement(jnp.stack((ph_a, ph_b)), config.ph_analyzer_selection)
        sensed_orp = select_redundant_measurement(jnp.stack((orp_a, orp_b)), config.orp_analyzer_selection)
        true_level = state.sump.volume
        makeup_valve_closed = hysteresis_state(
            state.makeup_valve_closed,
            config.sump_geometry.level_m(state.sump.volume) * 1000.0,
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
            dynamic.caustic,
            dt,
            k_caustic,
            measured_pv=sensed_ph,
        )
        new_bleach, sensed_orp, bleach_pump, bleach_pi = dosing_step(
            state.bleach_loop,
            orp_sp,
            true_orp,
            dynamic.bleach,
            dt,
            k_bleach,
            measured_pv=sensed_orp,
        )
        new_makeup, sensed_makeup_flow, makeup_valve_position, makeup_pi = dosing_step(
            state.makeup_loop,
            makeup_flow_sp,
            true_makeup_flow,
            dynamic.makeup,
            dt,
            k_makeup,
        )
        makeup_valve_position = jnp.where(
            makeup_valve_closed,
            dynamic.makeup.output_min,
            makeup_valve_position,
        )
        makeup_valve_delivery = makeup_valve_model.deliver(makeup_valve_position, 0)
        makeup_valve_position = makeup_valve_delivery.realized_command
        new_makeup = replace(new_makeup, actuator_output=makeup_valve_position)

        caustic_delivery = caustic_pump_model.deliver(
            caustic_pump,
            _PUMP_DEVICE_NAMES.index(config.caustic_pump_device),
        )
        bleach_delivery = bleach_pump_model.deliver(
            bleach_pump,
            _PUMP_DEVICE_NAMES.index(config.bleach_pump_device),
        )
        caustic_pump = caustic_delivery.realized_command
        bleach_pump = bleach_delivery.realized_command

        liquid_temperature_k = state.sump.temperature + 273.15
        liquid_pressure_pa = jnp.array(dynamic.contactor.pressure_pa)
        recirculation_stream = Stream(
            flow=recirc_flow,
            components=jnp.stack((state.sump.oxidant, state.sump.alkalinity, state.sump.sulfide)),
            temperature_k=liquid_temperature_k,
            pressure_pa=liquid_pressure_pa,
            schema=_H2S_LIQUID_SCHEMA,
            phase=Phase.LIQUID,
        )
        caustic_stock_stream = Stream(
            flow=caustic_delivery.flow / 1000.0,
            components=jnp.array([0.0, dynamic.sump.caustic_yield * 1_000_000.0, 0.0]),
            temperature_k=liquid_temperature_k,
            pressure_pa=liquid_pressure_pa,
            schema=_H2S_LIQUID_SCHEMA,
            phase=Phase.LIQUID,
        )
        bleach_stock_stream = Stream(
            flow=bleach_delivery.flow / 1000.0,
            components=jnp.array([dynamic.sump.bleach_yield * 1000.0, 0.0, 0.0]),
            temperature_k=liquid_temperature_k,
            pressure_pa=liquid_pressure_pa,
            schema=_H2S_LIQUID_SCHEMA,
            phase=Phase.LIQUID,
        )
        contactor_stream = mix_streams(
            recirculation_stream,
            caustic_stock_stream,
            bleach_stock_stream,
            temperature_k=liquid_temperature_k,
            pressure_pa=liquid_pressure_pa,
        )
        contactor_sump = replace(
            state.sump,
            oxidant=contactor_stream.components[0],
            alkalinity=contactor_stream.components[1],
            sulfide=contactor_stream.components[2],
        )
        contactor_ph = compute_ph(contactor_sump, dynamic.ph_amplitude)
        gas_inlet = GasInlet(gas_flow=gas_flow, h2s_ppm=h2s_ppm, temperature=gas_temperature)
        contactor_result = compute_removal(
            gas_inlet,
            oxidant=contactor_sump.oxidant,
            alkalinity=contactor_sump.alkalinity,
            recirc_flow=contactor_stream.flow,
            ph=contactor_ph,
            sulfide=contactor_sump.sulfide,
            params=dynamic.contactor,
        )
        measured_inlet_h2s = jnp.clip(
            h2s_ppm,
            config.inlet_h2s_analyzer_min_ppm,
            config.inlet_h2s_analyzer_max_ppm,
        )
        measured_outlet_h2s = jnp.clip(
            contactor_result.outlet_h2s_ppm,
            config.outlet_h2s_analyzer_min_ppm,
            config.outlet_h2s_analyzer_max_ppm,
        )
        measured_removal_efficiency = jnp.where(
            measured_inlet_h2s > 0.0,
            jnp.clip(1.0 - measured_outlet_h2s / jnp.maximum(measured_inlet_h2s, 1e-6), 0.0, 1.0),
            0.0,
        )

        # ── 5. Sump chemistry: advance with dosing + sulfide load ─
        sump_inputs = SumpInputs(
            bleach_flow=bleach_delivery.flow * (1000.0 / 60.0),
            caustic_flow=caustic_delivery.flow * (1000.0 / 60.0),
            makeup_flow=makeup_valve_delivery.flow,
            sulfide_load=contactor_result.sulfide_load,
        )
        sump = sump_step(
            state.sump, sump_inputs, dynamic.sump, dt,
        )
        new_sump = sump.state
        sump_overflow = jnp.maximum(
            state.sump.volume
            + makeup_valve_delivery.flow * (60.0 / 1000.0) * dt
            - new_sump.volume,
            0.0,
        )

        # ── 6. Observation ────────────────────────────────────────
        obs = _build_obs(
            H2SScrubberState(
                step_count=state.step_count + 1,
                supervisory_action=held_action,
                operator_setpoints=state.operator_setpoints,
                selector_modes=state.selector_modes,
                ph_analyzer_a=new_ph_a,
                ph_analyzer_b=new_ph_b,
                orp_analyzer_a=new_orp_a,
                orp_analyzer_b=new_orp_b,
                gas_source=new_gas,
                sump=new_sump,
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
            operator_setpoints=state.operator_setpoints,
            selector_modes=state.selector_modes,
            ph_analyzer_a=new_ph_a,
            ph_analyzer_b=new_ph_b,
            orp_analyzer_a=new_orp_a,
            orp_analyzer_b=new_orp_b,
            gas_source=new_gas,
            sump=new_sump,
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
            "inlet_h2s_ppm": measured_inlet_h2s,
            "true_inlet_h2s_ppm": h2s_ppm,
            "true_outlet_h2s_ppm": contactor_result.outlet_h2s_ppm,
            "true_removal_efficiency": contactor_result.removal_efficiency,
            "gas_flow": gas_flow,
            "gas_temperature_c": gas_temperature,
            "sump_temperature_c": new_sump.temperature,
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
            "contactor_oxidant": contactor_sump.oxidant,
            "contactor_alkalinity": contactor_sump.alkalinity,
            "sensed_makeup_flow": sensed_makeup_flow,
            "caustic_pump": caustic_pump,
            "bleach_pump": bleach_pump,
            "caustic_flow": sump_inputs.caustic_flow,
            "bleach_flow": sump_inputs.bleach_flow,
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
        day_frac = (plant.step_count % config.steps_per_day) / steps_per_day
        return jnp.array(
            [
                plant.caustic_loop.sensor_value / ph_scale,  # sensed pH (normalised)
                plant.bleach_loop.sensor_value / orp_scale,  # sensed ORP (normalised)
                config.sump_geometry.level_m(plant.sump.volume) / level_scale,  # sump level (normalised)
                inlet_h2s / h2s_scale,  # inlet H₂S
                outlet_h2s / h2s_scale,  # outlet H₂S
                gas_flow / flow_scale,  # gas flow
                removal_eff,  # removal efficiency (0–1)
                plant.caustic_loop.actuator_output / config.caustic_pump_max,
                plant.bleach_loop.actuator_output / config.bleach_pump_max,
                plant.makeup_loop.sensor_value / config.makeup_flow_max_l_per_min,
                plant.sump.temperature / 50.0,  # temperature (normalised)
                day_frac,  # diurnal phase
            ]
        )

    return reset, step
