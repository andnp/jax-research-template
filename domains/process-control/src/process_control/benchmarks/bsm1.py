"""Configurable BSM1 benchmark on the coupled activated-sludge flowsheet.

Alex et al. (2008), Benchmark Simulation Model no. 1:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf

Each control handle of Table 15 is driven by the agent, by a PI controller on a sensed plant quantity
(whose setpoint may itself be an agent action), or held fixed. Sensors, controllers, actuators, the
influent and the plant advance every control interval; the agent acts every `intervals_per_step`
intervals. Times are in hours, flows in m³/h and kLa in h⁻¹ throughout, actions included; the
performance indices in `info` keep the BSM1 per-day units. An interval whose plant advance fails holds the
whole benchmark state; `info["integration_status"]` reports the first failure and the episode terminates.

The benchmark needs float64 (`jax_enable_x64`): in float32 the slow particulate states stop moving after
weeks of simulated time. Observations and rewards are returned as float32.
"""

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators import lagged
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, LaggedActuatorState
from process_control.benchmarks.bsm1_measurements import (
    Measure,
    PlantSnapshot,
    measurements,
    stream_qualities,
    take_snapshot,
)
from process_control.benchmarks.bsm1_metrics import (
    EffluentLimits,
    effluent_quality_index,
    operational_cost_index,
    sludge_production,
)
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, latch_open_actions, step_controls
from process_control.control_slots.loop import Loop, PIControllerAdapter
from process_control.control_slots.modulator import Modulator
from process_control.control_slots.sources import Fixed, Open, Schedule, Setpoint, Source, evaluate_setpoint, evaluate_source
from process_control.controllers import pi_controller
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import BSM1_NITRATE_CONTROLLER, BSM1_OXYGEN_CONTROLLER, PIControllerState
from process_control.economics.bsm1_energy import aeration_energy, mixing_energy, pumping_energy
from process_control.feeds.bsm1_profiles import bsm1_influent, bsm1_influent_profiles
from process_control.integration import PROJECTION, Integrator
from process_control.integration_records import AdvanceStatus, first_failure, unless_failed
from process_control.kinetics import ZERO_CELSIUS
from process_control.plants.activated_sludge import (
    BSM1_LAYOUT,
    ActivatedSludgeLayout,
    activated_sludge_flowsheet,
    settled_state,
)
from process_control.scenarios import tabular_influent
from process_control.scenarios.tabular_influent import (
    DEFAULT_RANDOMIZATION,
    NO_RANDOMIZATION,
    InfluentRandomization,
    TabularInfluentState,
)
from process_control.scenarios.temperature import seasonal_temperature
from process_control.sensors import response_time
from process_control.sensors.response_time import (
    BSM1_CLASS_A,
    BSM1_CLASS_B0,
    BSM1_NITRATE_SENSOR,
    BSM1_OXYGEN_SENSOR,
    SensorParams,
    SensorState,
)
from process_control.streams import Stream
from process_control.units.layered_settler import reactor_solids, settler_solids

_DAY = 24.0
Q0_STAB = 18446.0 / _DAY

HANDLES = ("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w")
KLA_HANDLES = HANDLES[:5]
# Table 15, converted to hours.
HANDLE_LIMITS = {
    **dict.fromkeys(KLA_HANDLES, (0.0, 360.0 / _DAY)),
    "q_a": (0.0, 92230.0 / _DAY),
    "q_r": (0.0, 36892.0 / _DAY),
    "q_w": (0.0, 1844.6 / _DAY),
}


BSM1_OPEN_LOOP_REACTORS = (
    (30.0, 2.8082, 1149.1183, 82.1349, 2551.7631, 148.3886, 448.8459, 0.0042984, 5.3699, 7.9179, 1.2166, 5.2849, 4.9277),
    (30.0, 1.4588, 1149.1182, 76.3862, 2553.3824, 148.3083, 449.5167, 6.3132e-05, 3.6619, 8.3445, 0.88207, 5.0291, 5.0802),
    (30.0, 1.1495, 1149.1182, 64.8549, 2557.1288, 148.9404, 450.4123, 1.7184, 6.5408, 5.548, 0.82889, 4.3924, 4.6748),
    (30.0, 0.99532, 1149.1182, 55.694, 2559.18, 149.5262, 451.3087, 2.4289, 9.299, 2.9674, 0.76679, 3.879, 4.2935),
    (30.0, 0.88949, 1149.1182, 49.3056, 2559.341, 149.7963, 452.2051, 0.49094, 10.4152, 1.7334, 0.68828, 3.5272, 4.1256),
)
BSM1_OPEN_LOOP_LAYER_TSS = (6393.9599, 356.0738, 356.0738, 356.0738, 356.0738, 356.0738, 68.9779, 29.5402, 18.1132, 12.4969)


def bsm1_open_loop_state() -> dict[str, jax.Array]:
    return settled_state(BSM1_LAYOUT, jnp.array(BSM1_OPEN_LOOP_REACTORS), jnp.array(BSM1_OPEN_LOOP_LAYER_TSS))


_LOOP_MODES = LoopModeCodes(remote=1, local=0)


def default_bsm1_drives() -> dict[str, Source | Loop]:
    return {
        "kla_1": Fixed(0.0),
        "kla_2": Fixed(0.0),
        "kla_3": Open("kla_34", *HANDLE_LIMITS["kla_3"]),
        "kla_4": Open("kla_34", *HANDLE_LIMITS["kla_4"]),
        "kla_5": Open("kla_5", *HANDLE_LIMITS["kla_5"]),
        "q_a": Loop(PIControllerAdapter(BSM1_NITRATE_CONTROLLER), "s_nox_2", Fixed(1.0), _LOOP_MODES),
        "q_r": Fixed(Q0_STAB),
        "q_w": Open("q_w", *HANDLE_LIMITS["q_w"]),
    }


def default_bsm1_drive_sensors() -> dict[str, SensorParams]:
    return {"q_a": BSM1_NITRATE_SENSOR}


def bsm1_oxygen_loop(setpoint: Setpoint, measurement: str = "oxygen_5") -> Loop:
    return Loop(PIControllerAdapter(BSM1_OXYGEN_CONTROLLER), measurement, setpoint, _LOOP_MODES)


def bsm1_aerated_drives(
    setpoint: Setpoint,
) -> tuple[dict[str, Source | Loop], dict[str, SensorParams], dict[str, str]]:
    drives = default_bsm1_drives()
    sensors = default_bsm1_drive_sensors()
    measurement_sources: dict[str, str] = {}
    for name in ("kla_3", "kla_4", "kla_5"):
        measurement = f"oxygen_5:{name}"
        drives[name] = bsm1_oxygen_loop(setpoint, measurement)
        sensors[name] = BSM1_OXYGEN_SENSOR
        measurement_sources[measurement] = "oxygen_5"
    return drives, sensors, measurement_sources


def _control_layout(
    drives: Mapping[str, Source | Loop],
    modulators: tuple[Modulator, ...],
    default_period: int,
) -> tuple[ActionSpace, dict[str, tuple[float, float]]]:
    direct_drives = tuple(drives[name] for name in HANDLES if name in drives and not isinstance(drives[name], Loop))
    loop_drives = tuple(drives[name] for name in HANDLES if name in drives and isinstance(drives[name], Loop))
    extra_drives = tuple(drive for name, drive in drives.items() if name not in HANDLES)
    space = ActionSpace.collect((*direct_drives, *loop_drives, *modulators, *extra_drives), default_period)
    bounds: dict[str, tuple[float, float]] = {}
    for name, drive in drives.items():
        if name in HANDLES:
            bounds[name] = HANDLE_LIMITS[name]
        elif isinstance(drive, Open):
            bounds[name] = (drive.low, drive.high)
        elif isinstance(drive, Fixed):
            bounds[name] = (float(drive.value), float(drive.value))
        else:
            raise ValueError(f"an external PI drive needs explicit handle limits: {name!r}")
    return space, bounds


def _pi_controller_states(states: Mapping[str, object]) -> dict[str, PIControllerState]:
    result: dict[str, PIControllerState] = {}
    for name, state in states.items():
        if not isinstance(state, PIControllerState):
            raise TypeError(f"expected a PI controller state for {name!r}")
        result[name] = state
    return result


def _initial_handle(name: str, drive: Source | Loop, operating: Mapping[str, float]) -> jax.Array:
    value = drive.value if isinstance(drive, Fixed) else operating[name]
    return jnp.asarray(value)


@dataclass(frozen=True)
class InfluentTemperature:
    """The reactors run at the temperature recorded with the influent profile."""


@dataclass(frozen=True)
class SeasonalTemperature:
    """A sinusoidal annual temperature, °C, starting at `phase` of its period, or a random phase each episode.

    The period is the 364-day (52-week) year of the BSM1_LT influent, whose evaluation spans its final
    364 days: Alex et al., Long Term Benchmark Simulation Model no. 1 (BSM1_LT), Secs. 2.6 and 6.
    """

    mean: float = 15.0
    amplitude: float = 5.0
    period: float = 364.0 * _DAY
    phase: float | None = None


@dataclass(frozen=True)
class RecordedTemperature:
    """A periodic hourly wastewater-temperature record and its episode start day."""

    series: jax.Array
    start_day: int | jax.Array | None = None
    record_start_date: date | None = None

    def __post_init__(self) -> None:
        if self.series.ndim != 1 or self.series.shape[0] == 0 or self.series.shape[0] % 24:
            raise ValueError("a recorded temperature series needs whole days of hourly values")
        if self.start_day is not None and not isinstance(self.start_day, jax.core.Tracer):
            days = self.series.shape[0] // 24
            if not 0 <= int(self.start_day) < days:
                raise ValueError(f"start_day must be in [0, {days})")


type TemperatureModel = InfluentTemperature | SeasonalTemperature | RecordedTemperature


@dataclass(frozen=True)
class Observation:
    """A plant quantity, read through `sensor` (exactly when unset) and divided by `scale`."""

    quantity: str
    scale: float
    sensor: SensorParams | None = None


# Table 14, converted to hours.
AMMONIA_SENSOR = SensorParams(BSM1_CLASS_B0, low=0.0, high=20.0, noise_std=0.5)
INFLUENT_AMMONIA_SENSOR = SensorParams(BSM1_CLASS_B0, low=0.0, high=50.0, noise_std=1.25)
FLOW_SENSOR = SensorParams(BSM1_CLASS_A, low=0.0, high=100000.0 / _DAY, noise_std=2500.0 / _DAY)
SOLIDS_SENSOR = SensorParams(BSM1_CLASS_A, low=0.0, high=10000.0, noise_std=250.0)
EFFLUENT_SOLIDS_SENSOR = SensorParams(BSM1_CLASS_A, low=0.0, high=200.0, noise_std=5.0)
BLANKET_SENSOR = SensorParams(BSM1_CLASS_A, low=0.0, high=5.0, noise_std=0.125)
TEMPERATURE_SENSOR = SensorParams(BSM1_CLASS_A, low=5.0, high=35.0, noise_std=0.5)

# Concentrations are scaled by their sensor's range, flows by the handle limits or Q0,stab, so each
# reads roughly within [0, 1] at dry weather.
DEFAULT_OBSERVATIONS = (
    Observation("oxygen_3", 10.0, BSM1_OXYGEN_SENSOR),
    Observation("oxygen_4", 10.0, BSM1_OXYGEN_SENSOR),
    Observation("oxygen_5", 10.0, BSM1_OXYGEN_SENSOR),
    Observation("s_nox_2", 20.0, BSM1_NITRATE_SENSOR),
    Observation("s_nox_5", 20.0, BSM1_NITRATE_SENSOR),
    Observation("s_nh_5", 20.0, AMMONIA_SENSOR),
    Observation("effluent_s_nh", 20.0, AMMONIA_SENSOR),
    Observation("effluent_tss", 200.0, EFFLUENT_SOLIDS_SENSOR),
    Observation("influent_flow", 4.0 * Q0_STAB, FLOW_SENSOR),
    Observation("influent_s_nh", 50.0, INFLUENT_AMMONIA_SENSOR),
    Observation("mlss", 10000.0, SOLIDS_SENSOR),
    Observation("underflow_tss", 10000.0, SOLIDS_SENSOR),
    Observation("blanket_height", 4.0, BLANKET_SENSOR),
    Observation("temperature", 25.0, TEMPERATURE_SENSOR),
    Observation("kla_3", HANDLE_LIMITS["kla_3"][1]),
    Observation("kla_5", HANDLE_LIMITS["kla_5"][1]),
    Observation("q_a", HANDLE_LIMITS["q_a"][1]),
    Observation("q_w", HANDLE_LIMITS["q_w"][1]),
)

@dataclass(frozen=True)
class RewardWeights:
    """The reward is −scale · Σ weight · term, each term averaged over the agent step.

    Terms: `effluent_quality` is the BSM1 EQ (kg pollution units/d); `aeration_energy`, `pumping_energy`
    and `mixing_energy` are kWh/d; `sludge_production` is the BSM1 SP, the change in plant solids plus
    the wasted solids (kg SS/d); `sludge_wastage` the wasted solids alone (kg SS/d); `limit_violation`
    sums the relative exceedance of each Table 9 effluent limit.

    The defaults price effluent quality against the operational cost index OCI = AE + PE + ME + 5·SP one
    unit for one, the way BSM1 ranks strategies on both, so aerating harder pays only while it buys
    more effluent quality than it costs in energy. A violation of 10 % over a limit costs as much as
    200 pollution units/d. The scale brings a dry-weather reward near −2.
    """

    effluent_quality: float = 1.0
    aeration_energy: float = 1.0
    pumping_energy: float = 1.0
    mixing_energy: float = 1.0
    sludge_production: float = 5.0
    sludge_wastage: float = 0.0
    limit_violation: float = 2000.0
    scale: float = 1e-4


@dataclass(frozen=True)
class OperatingPoint:
    """Handle values the plant starts at (h⁻¹, m³/h); by default the open-loop point of Tables 6-8."""

    kla_1: float = 0.0
    kla_2: float = 0.0
    kla_3: float = 240.0 / _DAY
    kla_4: float = 240.0 / _DAY
    kla_5: float = 84.0 / _DAY
    q_a: float = 55338.0 / _DAY
    q_r: float = Q0_STAB
    q_w: float = 385.0 / _DAY

    def values(self) -> dict[str, float]:
        values = (self.kla_1, self.kla_2, self.kla_3, self.kla_4, self.kla_5, self.q_a, self.q_r, self.q_w)
        return dict(zip(HANDLES, values, strict=True))


class BSM1StateExtension(Protocol):
    def reset(self, snapshot: PlantSnapshot) -> dict[str, jax.Array]: ...

    def advance(
        self,
        state: dict[str, jax.Array],
        record: Mapping[str, jax.Array],
        time: jax.Array,
        dt: jax.Array,
    ) -> dict[str, jax.Array]: ...


@dataclass(frozen=True)
class BSM1Config:
    """The configurable BSM1 benchmark.

    The plant starts from `initial_reactors` (flow order, biology schema) and settler layer TSS bottom first,
    with handles, actuators and controllers at `operating_point` and every sensor settled, so a plant at
    that steady state starts without a transient. `substeps` RK4 steps per control interval keep the
    anoxic oxygen balance stable, which needs steps of at most about 20 s.
    """

    drives: dict[str, Source | Loop] = field(default_factory=default_bsm1_drives)
    drive_sensors: dict[str, SensorParams] = field(default_factory=default_bsm1_drive_sensors)
    measurement_sources: dict[str, str] = field(default_factory=dict)
    modulators: tuple[Modulator, ...] = ()
    observations: tuple[Observation, ...] = DEFAULT_OBSERVATIONS
    reward: RewardWeights = field(default_factory=RewardWeights)
    temperature: TemperatureModel = field(default_factory=InfluentTemperature)
    influent: InfluentRandomization = DEFAULT_RANDOMIZATION
    initial_reactors: tuple[tuple[float, ...], ...] = BSM1_OPEN_LOOP_REACTORS
    initial_layer_tss: tuple[float, ...] = BSM1_OPEN_LOOP_LAYER_TSS
    initial_settler_components: tuple[tuple[float, ...], ...] | None = None
    operating_point: OperatingPoint = field(default_factory=OperatingPoint)
    blanket_threshold: float = 1500.0
    control_interval: float = 1.0 / 60.0
    intervals_per_step: int = 15
    substeps: int = 4
    state_extension: BSM1StateExtension | None = None
    scorer: "BSM1Scorer | None" = None
    additional_inlets: Callable[[Mapping[str, jax.Array]], Mapping[str, Stream]] | None = None
    extension_observations: tuple[str, ...] = ()
    integrator: Integrator = "rk4"
    record_projection_clipping: bool = False

    def __post_init__(self) -> None:
        if len(BSM1_LAYOUT.volumes) != len(KLA_HANDLES):
            raise ValueError(f"BSM1 aerates {len(KLA_HANDLES)} reactors, the layout has {len(BSM1_LAYOUT.volumes)}")
        if self.control_interval <= 0 or self.intervals_per_step < 1 or self.substeps < 1:
            raise ValueError("the control interval must be positive, with at least one interval per step and one substep")
        missing_drives = set(HANDLES) - set(self.drives)
        if missing_drives:
            raise ValueError(f"BSM1 drives are missing handles: {sorted(missing_drives)}")
        for name in HANDLES:
            drive = self.drives[name]
            if isinstance(drive, Fixed) and not HANDLE_LIMITS[name][0] <= float(drive.value) <= HANDLE_LIMITS[name][1]:
                raise ValueError(f"fixed {name} = {drive.value} lies outside its limits {HANDLE_LIMITS[name]}")
        loop_names = {name for name, drive in self.drives.items() if isinstance(drive, Loop)}
        if loop_names != set(self.drive_sensors):
            raise ValueError("each BSM1 loop needs exactly one drive sensor")
        loop_measurements = tuple(drive.measurement for drive in self.drives.values() if isinstance(drive, Loop))
        if len(loop_measurements) != len(set(loop_measurements)):
            raise ValueError("each BSM1 loop needs a distinct measurement key")


@jax_dataclass
class BSM1State:
    plant: dict[str, jax.Array]
    influent: TabularInfluentState
    temperature_phase: jax.Array
    time: jax.Array
    handles: dict[str, jax.Array]
    setpoints: dict[str, jax.Array]
    actuators: dict[str, LaggedActuatorState]
    controllers: dict[str, PIControllerState]
    controller_sensors: dict[str, SensorState]
    observation_sensors: dict[str, SensorState]
    extension_state: dict[str, jax.Array]


class BSM1Scorer(Protocol):
    def score(
        self,
        record: Mapping[str, jax.Array],
        start: BSM1State,
        end: BSM1State,
        info: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]: ...


type ResetFn = Callable[[jax.Array], tuple[BSM1State, jax.Array]]
type StepFn = Callable[[BSM1State, jax.Array, jax.Array], tuple[BSM1State, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]]


def _arrays(values: Mapping[str, object]) -> dict[str, jax.Array]:
    arrays = {name: value for name, value in values.items() if isinstance(value, jax.Array)}
    if len(arrays) != len(values):
        raise TypeError(f"expected arrays, got {values}")
    return arrays


def require_float64() -> None:
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "the BSM1 benchmark needs float64: set jax_enable_x64 before building or tracing it, "
            "since in float32 its slow particulate states stop moving"
        )


def bsm1_action_bounds(config: BSM1Config) -> tuple[tuple[float, ...], tuple[float, ...]]:
    space = bsm1_action_space(config)
    return (
        tuple(action.low for action in space.actions),
        tuple(action.high for action in space.actions),
    )


def bsm1_action_space(config: BSM1Config) -> ActionSpace:
    return _control_layout(config.drives, config.modulators, config.intervals_per_step)[0]


def make_bsm1_benchmark(config: BSM1Config) -> tuple[ResetFn, StepFn]:
    return _make_bsm1_benchmark(config, BSM1_LAYOUT)


def make_bsm1_benchmark_with_layout[P](config: BSM1Config, layout: ActivatedSludgeLayout[P]) -> tuple[ResetFn, StepFn]:
    return _make_bsm1_benchmark(config, layout)


def _make_bsm1_benchmark[P](config: BSM1Config, layout: ActivatedSludgeLayout[P]) -> tuple[ResetFn, StepFn]:
    require_float64()
    flowsheet = activated_sludge_flowsheet(layout)
    modes = flowsheet.initial_context({})
    influent_params = bsm1_influent(layout.biology, config.influent)
    drives = config.drives
    modulators = config.modulators
    space, handle_bounds = _control_layout(drives, modulators, config.intervals_per_step)
    loop_drives = {name: drive for name, drive in drives.items() if isinstance(drive, Loop)}
    catalog = measurements(layout, config.blanket_threshold, HANDLES, tuple(loop_drives))

    def lookup(quantity: str) -> Measure:
        if quantity not in catalog:
            raise ValueError(f"unknown plant quantity {quantity!r}; available: {sorted(catalog)}")
        return catalog[quantity]

    controller_measures = {
        name: lookup(config.measurement_sources.get(drive.measurement, drive.measurement)) for name, drive in loop_drives.items()
    }
    extension_keys = set(config.extension_observations)

    def empty_extension_measure(snapshot: PlantSnapshot) -> jax.Array:
        del snapshot
        return jnp.zeros(())

    observation_measures = [
        empty_extension_measure if observation.quantity in extension_keys else lookup(observation.quantity)
        for observation in config.observations
    ]
    extension_observation_indices = {
        index: observation.quantity for index, observation in enumerate(config.observations) if observation.quantity in extension_keys
    }
    sensed = {str(index): observation.sensor for index, observation in enumerate(config.observations) if observation.sensor is not None}
    scales = jnp.array([observation.scale for observation in config.observations])
    action_low, action_high = space.low, space.high
    volumes = jnp.array(layout.volumes)
    schema = layout.biology.schema
    composition = layout.biology.composition_matrix(layout.biology.kinetics_params)
    dt = jnp.array(config.control_interval)
    step_days = config.control_interval * config.intervals_per_step / _DAY

    model = config.temperature
    if isinstance(model, RecordedTemperature):
        series = jnp.asarray(model.series)
        record_years = jnp.asarray(
            [
                (model.record_start_date + timedelta(days=day)).year if model.record_start_date is not None else 0
                for day in range(series.shape[0] // 24)
            ],
            dtype=jnp.int32,
        )

        def temperature_at(time: jax.Array, phase: jax.Array, profile_temperature: jax.Array) -> jax.Array:
            del profile_temperature
            position = jnp.mod(phase + time, series.shape[0])
            lower_index = jnp.floor(position).astype(jnp.int32)
            fraction = position - lower_index
            upper_index = (lower_index + 1) % series.shape[0]
            # Wrapping keeps longer RL episodes inside the finite weather record.
            return series[lower_index] * (1.0 - fraction) + series[upper_index] * fraction

        def calendar_year_at(time: jax.Array, phase: jax.Array) -> jax.Array:
            day = jnp.floor(jnp.mod(phase + time + 1e-6, series.shape[0]) / _DAY).astype(jnp.int32)
            return record_years[day]
    elif isinstance(model, InfluentTemperature):

        def temperature_at(time: jax.Array, phase: jax.Array, profile_temperature: jax.Array) -> jax.Array:
            del time, phase
            return profile_temperature

        def calendar_year_at(time: jax.Array, phase: jax.Array) -> jax.Array:
            del time, phase
            return jnp.zeros((), dtype=jnp.int32)
    else:

        def temperature_at(time: jax.Array, phase: jax.Array, profile_temperature: jax.Array) -> jax.Array:
            del profile_temperature
            return seasonal_temperature(time, phase, model.mean, model.amplitude, model.period)

        def calendar_year_at(time: jax.Array, phase: jax.Array) -> jax.Array:
            del time, phase
            return jnp.zeros((), dtype=jnp.int32)

    def signals_of(handles: Mapping[str, jax.Array], temperature: jax.Array) -> dict[str, jax.Array]:
        return {
            **{name: handles[name] for name in KLA_HANDLES},
            "q_a": handles["q_a"],
            "q_r": handles["q_r"],
            "q_underflow": handles["q_r"] + handles["q_w"],
            "temperature": temperature,
            "temperature_k": temperature + ZERO_CELSIUS,
        }

    def inlet_streams(actions: Mapping[str, jax.Array]) -> Mapping[str, Stream]:
        return {} if config.additional_inlets is None else config.additional_inlets(actions)

    def source_context(state: BSM1State) -> tuple[Stream, dict[str, jax.Array]]:
        profile_stream, profile_temperature = tabular_influent.influent(state.influent, influent_params)
        temperature = temperature_at(state.time, state.temperature_phase, profile_temperature)
        return profile_stream, {"temperature": temperature}

    def reset_handle(
        name: str,
        drive: Source | Loop,
        actions: Mapping[str, jax.Array],
        state: BSM1State,
        context: Mapping[str, jax.Array],
    ) -> jax.Array:
        if not isinstance(drive, Schedule):
            return state.handles[name]
        return jnp.clip(evaluate_source(drive, actions, state.time, context), *handle_bounds[name])

    def snapshot(
        state: BSM1State,
        setpoints: Mapping[str, jax.Array],
        additional_inlets: Mapping[str, Stream],
        profile_stream: Stream,
        context: Mapping[str, jax.Array],
    ) -> PlantSnapshot:
        temperature = context["temperature"]
        signals = signals_of(state.handles, temperature)
        stream = dataclasses.replace(profile_stream, temperature_k=signals["temperature_k"])
        return take_snapshot(flowsheet, layout, state.plant, stream, signals, state.handles, setpoints, additional_inlets, state.time)

    def initial_phase(rng_key: jax.Array) -> jax.Array:
        if isinstance(model, SeasonalTemperature):
            return jax.random.uniform(rng_key) if model.phase is None else jnp.asarray(model.phase)
        if isinstance(model, RecordedTemperature):
            if model.start_day is None:
                day = jax.random.randint(rng_key, (), 0, series.shape[0] // 24)
            else:
                day = jnp.asarray(model.start_day)
            return jnp.asarray(day * 24.0)
        return jnp.zeros(())

    def solids_inventory(plant: Mapping[str, jax.Array]) -> jax.Array:
        reactors = jnp.stack([plant[name] for name in layout.reactors])
        schema = layout.biology.schema
        return (reactor_solids(reactors, volumes, schema) + settler_solids(plant["settler"], layout.settler, schema)) / 1000.0

    def observe_projection(raw: Mapping[str, object], projected: Mapping[str, object]) -> Mapping[str, jax.Array]:
        clipped_n = sum(
            (
                stream_qualities(jnp.asarray(projected[name]) - jnp.asarray(raw[name]), composition, schema)["n_tot"] * volume
                for name, volume in zip(layout.reactors, layout.volumes, strict=True)
            ),
            jnp.zeros((), jnp.float64),
        )
        return {"nitrogen_g": clipped_n}

    def setpoints_from(
        actions: Mapping[str, jax.Array], time: jax.Array, context: Mapping[str, jax.Array]
    ) -> dict[str, jax.Array]:
        return {name: evaluate_setpoint(drive.setpoint, actions, time, context) for name, drive in loop_drives.items()}

    def reset(rng_key: jax.Array) -> tuple[BSM1State, jax.Array]:
        require_float64()
        influent_key, phase_key, controller_key, observation_key = jax.random.split(rng_key, 4)
        operating = config.operating_point.values()
        initial_actions = {name: jnp.asarray(low) for name, low in zip(space.names, space.low, strict=True)}
        for drive in loop_drives.values():
            setpoint = drive.setpoint
            if isinstance(setpoint, Open):
                initial_actions[setpoint.name] = jnp.asarray((setpoint.low + setpoint.high) / 2)
        handles = {
            name: _initial_handle(name, drives[name], operating) for name in HANDLES
        }
        initial_inlets = inlet_streams(initial_actions)
        unsensed = BSM1State(
            plant={
                **settled_state(layout, jnp.array(config.initial_reactors), jnp.array(config.initial_layer_tss)),
                **({} if config.initial_settler_components is None else {"settler": jnp.array(config.initial_settler_components)}),
            },
            influent=tabular_influent.reset(influent_params, influent_key),
            temperature_phase=initial_phase(phase_key),
            time=jnp.zeros(()),
            handles=handles,
            setpoints={},
            actuators={name: lagged.reset(handles[name], BSM1_KLA_ACTUATOR) for name in KLA_HANDLES},
            controllers={},
            controller_sensors={},
            observation_sensors={},
            extension_state={},
        )
        profile_stream, context = source_context(unsensed)
        handles = {
            name: reset_handle(name, drives[name], initial_actions, unsensed, context)
            for name in HANDLES
        }
        actuators = {name: lagged.reset(handles[name], BSM1_KLA_ACTUATOR) for name in KLA_HANDLES}
        setpoints = setpoints_from(initial_actions, unsensed.time, context)
        unsensed = dataclasses.replace(unsensed, handles=handles, setpoints=setpoints, actuators=actuators)
        plant_now = snapshot(unsensed, setpoints, initial_inlets, profile_stream, context)
        extension_state = {} if config.state_extension is None else config.state_extension.reset(plant_now)

        controller_sensors: dict[str, SensorState] = {}
        controllers: dict[str, PIControllerState] = {}
        for index, (name, drive) in enumerate(loop_drives.items()):
            sensor = config.drive_sensors[name]
            controller_sensors[name] = response_time.reset(
                controller_measures[name](plant_now), sensor, jax.random.fold_in(controller_key, index)
            )
            if not isinstance(drive.controller, PIControllerAdapter):
                raise TypeError(f"BSM1 only supports PI loops, got {type(drive.controller).__name__} for {name!r}")
            controllers[name] = pi_controller.track_output(
                PIControllerState(integral=jnp.zeros(())),
                controller_sensors[name].reading,
                setpoints[name],
                handles[name],
                drive.controller.params,
            )
        readings = jnp.stack([measure(plant_now) for measure in observation_measures])
        observation_sensors = {
            key: response_time.reset(readings[int(key)], sensor, jax.random.fold_in(observation_key, int(key))) for key, sensor in sensed.items()
        }
        state = dataclasses.replace(
            unsensed,
            controllers=controllers,
            controller_sensors=controller_sensors,
            observation_sensors=observation_sensors,
            extension_state=extension_state,
        )
        readings = readings.at[jnp.array(tuple(extension_observation_indices), dtype=jnp.int32)].set(
            jnp.stack([extension_state[key] for key in extension_observation_indices.values()])
        ) if extension_observation_indices else readings
        return state, (readings / scales).astype(jnp.float32)

    def interval(
        state: BSM1State,
        actions: ControlSlotsState,
        rng_key: jax.Array,
    ) -> tuple[BSM1State, dict[str, jax.Array]]:
        profile_stream, context = source_context(state)
        setpoints = setpoints_from(actions.held_open_values, state.time, context)
        additional_inlets = inlet_streams(actions.held_open_values)
        plant_now = snapshot(state, setpoints, additional_inlets, profile_stream, context)
        temperature = context["temperature"]

        controller_sensors: dict[str, SensorState] = {}
        measurements_by_name: dict[str, jax.Array] = {}
        for name, drive in loop_drives.items():
            controller_sensors[name], reading = response_time.step(
                state.controller_sensors[name], controller_measures[name](plant_now), config.drive_sensors[name], dt
            )
            measurements_by_name[drive.measurement] = reading

        slot_loop_states: dict[str, object] = dict(state.controllers)
        control_output = step_controls(
            drives,
            modulators,
            handle_bounds,
            actions._replace(loop_states=slot_loop_states),
            state.time,
            context,
            measurements_by_name,
            dt,
        )
        commands = control_output.commands
        controllers = _pi_controller_states(control_output.state.loop_states)

        actuators: dict[str, LaggedActuatorState] = {}
        handles: dict[str, jax.Array] = {}
        for name in KLA_HANDLES:
            actuators[name], handles[name] = lagged.step(state.actuators[name], commands[name], BSM1_KLA_ACTUATOR, dt)
        for name in HANDLES[len(KLA_HANDLES) :]:
            handles[name] = jnp.clip(commands[name], *HANDLE_LIMITS[name])

        plant = flowsheet.advance(
            state.plant,
            {"influent": plant_now.influent, **additional_inlets},
            signals_of(handles, temperature),
            dt,
            config.substeps,
            modes,
            integrator=config.integrator,
            observe_projection=observe_projection if config.record_projection_clipping else None,
        )
        observation_sensors: dict[str, SensorState] = {}
        readings = []
        for index, measure in enumerate(observation_measures):
            true_value = measure(plant_now)
            key = str(index)
            if key in sensed:
                observation_sensors[key], true_value = response_time.step(state.observation_sensors[key], true_value, sensed[key], dt)
            readings.append(true_value)

        effluent = plant_now.effluent
        record = {
            "readings": jnp.stack(readings),
            "reactors": plant_now.reactors,
            "effluent": effluent.components,
            "effluent_flow": effluent.flow,
            "influent_n_tot": stream_qualities(
                plant_now.influent.components,
                layout.biology.composition_matrix(layout.biology.kinetics_params),
                layout.biology.schema,
            )["n_tot"],
            "waste_solids": plant_now.waste.flow * layout.biology.schema.tss(plant_now.waste.components),
            "kla": jnp.stack([handles[name] for name in KLA_HANDLES]),
            "q_in": plant_now.influent.flow,
            "q_a": plant_now.handles["q_a"],
            "q_r": plant_now.handles["q_r"],
            "q_w": plant_now.handles["q_w"],
            **{f"additional_inlet_{name}_flow": stream.flow for name, stream in additional_inlets.items()},
            "temperature": temperature,
            "calendar_year": calendar_year_at(state.time + dt, state.temperature_phase),
            "temperature_k": temperature + ZERO_CELSIUS,
            **{f"action_{name}": value for name, value in actions.held_open_values.items()},
            "split_deficit": plant_now.split_deficit,
            "integration_status": plant.status,
        }
        if config.record_projection_clipping:
            record["projection_clipped_reactor_n_g"] = plant.quadratures[PROJECTION]["nitrogen_g"]
        slot_loop_states: dict[str, object] = dict(controllers)
        advanced = BSM1State(
            plant=_arrays(plant.state),
            influent=tabular_influent.advance(state.influent, influent_params, dt, rng_key),
            temperature_phase=state.temperature_phase,
            time=state.time + dt,
            handles=handles,
            setpoints=setpoints,
            actuators=actuators,
            controllers=controllers,
            controller_sensors=controller_sensors,
            observation_sensors=observation_sensors,
            extension_state=(
                state.extension_state
                if config.state_extension is None
                else config.state_extension.advance(state.extension_state, record, state.time, dt)
            ),
        )
        # A partial plant advance moves nothing, so influent, sensors and clocks never run a full interval ahead of the plant.
        return unless_failed(plant.status, advanced, state), record

    def summarize(record: Mapping[str, jax.Array], start: BSM1State, end: BSM1State) -> dict[str, jax.Array]:
        params = layout.biology.kinetics_params
        effluent_flow = record["effluent_flow"]
        load = effluent_flow[:, None] * record["effluent"]
        mean_flow = jnp.mean(effluent_flow)
        composition = layout.biology.composition_matrix(params)
        schema = layout.biology.schema
        concentrations = stream_qualities(jnp.mean(load, axis=0) / jnp.maximum(mean_flow, 1e-9), composition, schema)
        per_interval = stream_qualities(record["effluent"], composition, schema)
        kla_per_day = record["kla"] * _DAY

        waste_solids = record["waste_solids"] * _DAY / 1000.0
        info = {
            "effluent_flow": mean_flow,
            **{
                f"effluent_{name}": concentrations[quality]
                for name, quality in (
                    ("cod", "cod"),
                    ("bod5", "bod5"),
                    ("tkn", "tkn"),
                    ("n_tot", "n_tot"),
                    ("tss", "tss"),
                    ("s_nh", "s_nh"),
                    ("s_no", "s_nox"),
                )
            },
            "effluent_load": jnp.mean(load, axis=0),
            "effluent_quality": effluent_quality_index(record["effluent"], layout.biology, effluent_flow * _DAY),
            "aeration_energy": aeration_energy(kla_per_day, volumes),
            "pumping_energy": pumping_energy(record["q_a"] * _DAY, record["q_r"] * _DAY, record["q_w"] * _DAY),
            "mixing_energy": mixing_energy(volumes, kla_per_day),
            "sludge_production": sludge_production(solids_inventory(start.plant), solids_inventory(end.plant), waste_solids, step_days),
            "sludge_wastage": jnp.mean(waste_solids),
            "solids_inventory": solids_inventory(end.plant),
            "limit_violation": jnp.mean(
                sum((jnp.maximum(per_interval[quality] / limit - 1.0, 0.0) for quality, limit in EffluentLimits().items()), jnp.zeros(()))
            ),
            "kla": jnp.mean(record["kla"], axis=0),
            "q_in": jnp.mean(record["q_in"]),
            "q_a": jnp.mean(record["q_a"]),
            "q_r": jnp.mean(record["q_r"]),
            "q_w": jnp.mean(record["q_w"]),
            "temperature": jnp.mean(record["temperature"]),
            "split_deficit": jnp.max(record["split_deficit"]),
            "infeasible_hydraulics": jnp.any(record["split_deficit"] > 0.0),
            "integration_status": first_failure(record["integration_status"]),
        }
        info["operational_cost"] = operational_cost_index(
            info["aeration_energy"], info["pumping_energy"], sp=info["sludge_production"], ec=0.0, me=info["mixing_energy"]
        )
        return info

    def reward_of(info: Mapping[str, jax.Array]) -> jax.Array:
        weights = config.reward
        cost = (
            weights.effluent_quality * info["effluent_quality"]
            + weights.aeration_energy * info["aeration_energy"]
            + weights.pumping_energy * info["pumping_energy"]
            + weights.mixing_energy * info["mixing_energy"]
            + weights.sludge_production * info["sludge_production"]
            + weights.sludge_wastage * info["sludge_wastage"]
            + weights.limit_violation * info["limit_violation"]
        )
        return -weights.scale * cost

    def step(state: BSM1State, action: jax.Array, rng_key: jax.Array):
        require_float64()
        clipped = jnp.clip(jnp.asarray(action, dtype=jnp.float64), action_low, action_high)
        actions = {name: clipped[index] for index, name in enumerate(space.names)}

        interval_keys = jax.random.split(rng_key, config.intervals_per_step)
        slot_loop_states: dict[str, object] = dict(state.controllers)
        control_state = ControlSlotsState(
            held_open_values={name: jnp.zeros_like(low) for name, low in zip(space.names, space.low, strict=True)},
            steps_until_decision={name: jnp.zeros((), dtype=jnp.int32) for name in space.names},
            loop_states=slot_loop_states,
        )
        latched_actions = latch_open_actions(space, control_state, actions)

        def scan_interval(current: BSM1State, key: jax.Array) -> tuple[BSM1State, dict[str, jax.Array]]:
            return interval(current, latched_actions, key)

        end, record = jax.lax.scan(scan_interval, state, interval_keys)
        info = summarize(record, state, end)
        if config.scorer is None:
            reward = reward_of(info)
        else:
            reward, score_info = config.scorer.score(record, state, end, info)
            if config.record_projection_clipping:
                score_info["projection_clipped_reactor_n_kg"] = (
                    jnp.sum(record["projection_clipped_reactor_n_g"]) / 1000.0
                )
            info = {**info, **score_info}
        readings = record["readings"][-1]
        if extension_observation_indices:
            readings = readings.at[jnp.array(tuple(extension_observation_indices), dtype=jnp.int32)].set(
                jnp.stack([end.extension_state[key] for key in extension_observation_indices.values()])
            )
        observation = (readings / scales).astype(jnp.float32)
        failed = info["integration_status"] != AdvanceStatus.SUCCESS
        return end, observation, reward.astype(jnp.float32), failed, info

    return reset, step


def _without_noise(sensor: SensorParams) -> SensorParams:
    return dataclasses.replace(sensor, noise_std=0.0)


def bsm1_reference_closed_loop(weather: str = "dry", sensor_noise: bool = True) -> BSM1Config:
    """The BSM1 default control strategy of Sec. 5 on one unrandomized weather profile, with no agent actions.

    kLa3 and kLa4 stay at 240 d⁻¹, the oxygen controller holds reactor 5 at 2 g/m³, the nitrate
    controller holds reactor 2 at 1 g N/m³, and Qr and Qw stay at 18446 and 385 m³/d. `weather` is one
    of the profiles `constant`, `dry`, `rain` or `storm`; the constant profile with `sensor_noise` off is
    the stabilisation run.
    """
    profiles = tuple(bsm1_influent_profiles())
    if weather not in profiles:
        raise ValueError(f"weather must be one of {profiles}, got {weather!r}")
    drives = default_bsm1_drives()
    drives.update(
        kla_3=Fixed(240.0 / _DAY),
        kla_4=Fixed(240.0 / _DAY),
        kla_5=bsm1_oxygen_loop(Fixed(2.0)),
        q_r=Fixed(Q0_STAB),
        q_w=Fixed(385.0 / _DAY),
    )
    sensors = default_bsm1_drive_sensors()
    sensors["kla_5"] = BSM1_OXYGEN_SENSOR
    if not sensor_noise:
        sensors = {name: _without_noise(sensor) for name, sensor in sensors.items()}
    weights = tuple(float(name == weather) for name in profiles)
    return BSM1Config(drives=drives, drive_sensors=sensors, influent=dataclasses.replace(NO_RANDOMIZATION, profile_weights=weights))


def bsm1_recycle_control() -> BSM1Config:
    """The agent sets the internal recycle Qa and the return sludge Qr; aeration follows the BSM1 default strategy."""
    drives = default_bsm1_drives()
    drives.update(
        kla_3=Fixed(240.0 / _DAY),
        kla_4=Fixed(240.0 / _DAY),
        kla_5=bsm1_oxygen_loop(Fixed(2.0)),
        q_a=Open("q_a", *HANDLE_LIMITS["q_a"]),
        q_r=Open("q_r", *HANDLE_LIMITS["q_r"]),
        q_w=Fixed(385.0 / _DAY),
    )
    sensors = default_bsm1_drive_sensors()
    sensors.pop("q_a")
    sensors["kla_5"] = BSM1_OXYGEN_SENSOR
    return BSM1Config(
        drives=drives,
        drive_sensors=sensors,
        observations=(*DEFAULT_OBSERVATIONS, Observation("q_r", HANDLE_LIMITS["q_r"][1])),
    )


def bsm1_combined_control() -> BSM1Config:
    """The agent sets the shared kLa of reactors 3 and 4, kLa5, Qa and Qr; wastage stays at 385 m³/d."""
    drives = default_bsm1_drives()
    drives.update(q_a=Open("q_a", *HANDLE_LIMITS["q_a"]), q_r=Open("q_r", *HANDLE_LIMITS["q_r"]), q_w=Fixed(385.0 / _DAY))
    sensors = default_bsm1_drive_sensors()
    sensors.pop("q_a")
    return BSM1Config(
        drives=drives,
        drive_sensors=sensors,
        observations=(*DEFAULT_OBSERVATIONS, Observation("q_r", HANDLE_LIMITS["q_r"][1])),
    )


def bsm1_long_term() -> BSM1Config:
    """The default control problem under a seasonal temperature cycle, starting each episode at a random time of year."""
    return BSM1Config(temperature=SeasonalTemperature())


def bsm1_sludge_control() -> BSM1Config:
    """The agent manages the sludge inventory through Qr and Qw; aeration and Qa follow the BSM1 default strategy."""
    drives = default_bsm1_drives()
    drives.update(
        kla_3=Fixed(240.0 / _DAY),
        kla_4=Fixed(240.0 / _DAY),
        kla_5=bsm1_oxygen_loop(Fixed(2.0)),
        q_r=Open("q_r", *HANDLE_LIMITS["q_r"]),
        q_w=Open("q_w", *HANDLE_LIMITS["q_w"]),
    )
    sensors = default_bsm1_drive_sensors()
    sensors["kla_5"] = BSM1_OXYGEN_SENSOR
    observations = (*DEFAULT_OBSERVATIONS, Observation("q_r", HANDLE_LIMITS["q_r"][1]), Observation("plant_sludge_age", 20.0 * _DAY))
    return BSM1Config(drives=drives, drive_sensors=sensors, observations=observations)


def bsm1_supervisory_control() -> BSM1Config:
    """The agent chooses the setpoints of the BSM1 oxygen and nitrate controllers; kLa3 and kLa4 stay at 240 d⁻¹."""
    drives = default_bsm1_drives()
    nitrate_loop = drives["q_a"]
    if not isinstance(nitrate_loop, Loop):
        raise TypeError("the BSM1 supervisory preset requires a nitrate loop")
    drives.update(
        kla_3=Fixed(240.0 / _DAY),
        kla_4=Fixed(240.0 / _DAY),
        kla_5=bsm1_oxygen_loop(Open("kla_5_setpoint", 0.5, 4.0)),
        q_a=dataclasses.replace(nitrate_loop, setpoint=Open("q_a_setpoint", 0.0, 4.0)),
        q_w=Fixed(385.0 / _DAY),
    )
    sensors = default_bsm1_drive_sensors()
    sensors["kla_5"] = BSM1_OXYGEN_SENSOR
    observations = (*DEFAULT_OBSERVATIONS, Observation("kla_5_setpoint", 4.0), Observation("q_a_setpoint", 4.0))
    return BSM1Config(drives=drives, drive_sensors=sensors, observations=observations)
