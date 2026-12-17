from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.plants.biology import BIOLOGY_QUALITIES
from process_control.scenarios import tabular_influent
from process_control.scenarios.tabular_influent import TabularInfluentParams, TabularInfluentState
from process_control.streams import Stream

from process_control_benchmarks.bsm1.config import BSM1Config, Fixed, InfluentTemperature, Loop, Open, RecordedTemperature, SeasonalTemperature
from process_control_benchmarks.bsm1.model import HANDLES, OPEN_LOOP_HANDLES, build_bsm1_model
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import status_info
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace

OBSERVATIONS = (
    "oxygen_3",
    "oxygen_4",
    "oxygen_5",
    "s_nox_2",
    "s_nox_5",
    "s_nh_5",
    "effluent_s_nh",
    "effluent_tss",
    "influent_flow",
    "influent_s_nh",
    "mlss",
    "underflow_tss",
    "blanket_height",
    "temperature",
    "kla_3",
    "kla_5",
    "q_a",
    "q_w",
)
OBSERVATION_SCALES = jnp.asarray(
    (10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 200.0, 4.0 * 18446.0 / 24.0, 50.0, 10000.0, 10000.0, 4.0, 25.0, 15.0, 15.0, 92230.0 / 24.0, 1844.6 / 24.0)
)


@dataclass(frozen=True)
class EmptyActionSpace:
    shape: tuple[int, ...] = (0,)
    low: jax.Array = field(default_factory=lambda: jnp.zeros((0,), jnp.float32))
    high: jax.Array = field(default_factory=lambda: jnp.zeros((0,), jnp.float32))

    def sample(self, key: jax.Array) -> jax.Array:
        del key
        return jnp.zeros((0,), jnp.float32)

    def contains(self, value: jax.Array) -> jax.Array:
        return jnp.asarray(value.shape == (0,))


@jax_dataclass
class BSM1ScenarioState:
    influent: TabularInfluentState
    temperature_phase: jax.Array
    time_h: jax.Array
    step_count: jax.Array
    initial_status: StepStatus
    last_observation: jax.Array
    last_sensors: dict[str, jax.Array]


@dataclass(frozen=True, eq=False)
class BSM1Environment:
    config: BSM1Config
    model: BoundModel
    influent_params: TabularInfluentParams
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace | EmptyActionSpace

    def default_params(self) -> EnvParams[Params, None]:
        return EnvParams(self.model.default_params(), None, {})

    def reset(self, key: jax.Array, params: EnvParams[Params, None]) -> tuple[jax.Array, EnvState[Handle, BSM1ScenarioState]]:
        scenario_key, model_key = jax.random.split(key)
        influent_key, phase_key = jax.random.split(scenario_key)
        influent = tabular_influent.reset(self.influent_params, influent_key)
        if isinstance(self.config.temperature, SeasonalTemperature) and self.config.temperature.phase is None:
            phase = jax.random.uniform(phase_key)
        elif isinstance(self.config.temperature, RecordedTemperature):
            start_day = self.config.temperature.start_day
            if start_day is None:
                start_day = jax.random.randint(phase_key, (), 0, self.config.temperature.series.shape[0] // 24)
            phase = jnp.asarray(start_day * 24.0, jnp.float64)
        else:
            phase = jnp.asarray(0.0)
        initial_actions = _default_actions(self.config)
        initial_handles = _handle_values(self.config, initial_actions)
        exogenous = _exogenous(self.config, self.influent_params, influent, phase, jnp.asarray(0.0), initial_handles)
        handle, sensors, status = self.model.init(model_key, params.model_params, exogenous)
        observation = _observation(sensors)
        scenario = BSM1ScenarioState(
            influent=influent,
            temperature_phase=phase,
            time_h=jnp.asarray(0.0),
            step_count=jnp.asarray(0, jnp.int32),
            initial_status=status,
            last_observation=observation,
            last_sensors=sensors,
        )
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, BSM1ScenarioState],
        action: jax.Array,
        params: EnvParams[Params, None],
    ) -> tuple[jax.Array, EnvState[Handle, BSM1ScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != self.action_space.shape:
            raise ValueError(f"BSM1 action must have shape {self.action_space.shape}, got {action.shape}")
        action = jnp.clip(jnp.asarray(action, jnp.float32), self.action_space.low, self.action_space.high)
        action_mapping = {
            spec.name: action[index].astype(jnp.float64)
            for index, spec in enumerate(self.model.specs.actions)
        }
        action_handles = _handle_values(self.config, action_mapping)
        root_key, reset_key = split_step_keys(key)

        initial = IntervalCarry(
            state.handle,
            state.scenario_state,
            jnp.asarray(0.0),
            jnp.asarray(True),
            state.scenario_state.initial_status,
            state.scenario_state.last_observation,
            jnp.asarray(0.0),
        )

        def transition(
            carry: IntervalCarry[Handle, BSM1ScenarioState, jax.Array], index: jax.Array
        ) -> IntervalProposal[Handle, BSM1ScenarioState, jax.Array]:
            scenario_state = carry.scenario_state
            key = interval_key(root_key, index)
            exogenous = _exogenous(
                self.config,
                self.influent_params,
                scenario_state.influent,
                scenario_state.temperature_phase,
                scenario_state.time_h,
                action_handles,
            )
            handle, sensors, status = self.model.step(
                carry.handle,
                action_mapping,
                exogenous,
                jax.random.fold_in(key, 1),
                params.model_params,
            )
            influent = tabular_influent.advance(
                scenario_state.influent,
                self.influent_params,
                jnp.asarray(self.config.control_interval_h),
                jax.random.fold_in(key, 2),
            )
            scenario = replace(
                scenario_state,
                influent=influent,
                time_h=scenario_state.time_h + self.config.control_interval_h,
                step_count=scenario_state.step_count + 1,
                initial_status=status,
                last_observation=_observation(scenario_state.last_sensors),
                last_sensors=sensors,
            )
            return IntervalProposal(
                handle,
                scenario,
                _observation(scenario_state.last_sensors),
                jnp.asarray(0.0),
                status,
                jnp.asarray(0.0),
            )

        final = scan_intervals(initial, jnp.arange(self.config.decision_intervals, dtype=jnp.int32), transition)
        handle, scenario = final.handle, final.scenario_state
        info = _decision_metrics(state.scenario_state.last_sensors, scenario.last_sensors, self.config)
        failure = final.status.integration_status != 0
        reward = _reward(info, self.config)
        done = failure
        reset_observation, reset_state = self.reset(reset_key, params)
        observation = jnp.where(done, reset_observation, scenario.last_observation)
        def choose(proposed: jax.Array, reset: jax.Array) -> jax.Array:
            return jnp.where(done, reset, proposed)

        next_state = jax.tree.map(choose, EnvState(
            handle,
            scenario,
            state.time_index + self.config.decision_intervals,
            state.episode_step + 1,
        ), reset_state)

        info.update(status_info(final.status, jnp.asarray(False)))
        info["terminal_observation"] = observation
        return observation, next_state, reward.astype(jnp.float32), done, info


def make_bsm1_environment(config: BSM1Config | None = None) -> BSM1Environment:
    selected = BSM1Config() if config is None else config
    model = build_bsm1_model(selected)
    from process_control.feeds.bsm1_profiles import bsm1_influent
    from process_control.plants.activated_sludge import BSM1_LAYOUT

    influent_params = bsm1_influent(BSM1_LAYOUT.biology, selected.influent)
    action_space = (
        EmptyActionSpace()
        if not model.specs.actions
        else BoundedArraySpace(
            (len(model.specs.actions),),
            tuple(_scalar_bound(spec.low) for spec in model.specs.actions),
            tuple(_scalar_bound(spec.high) for spec in model.specs.actions),
        )
    )
    return BSM1Environment(
        selected,
        model,
        influent_params,
        BoundedArraySpace((len(OBSERVATIONS),), 0.0, 1.0),
        action_space,
    )


def _exogenous(
    config: BSM1Config,
    influent_params: TabularInfluentParams,
    influent_state: TabularInfluentState,
    phase: jax.Array,
    time_h: jax.Array,
    actions: Mapping[str, jax.Array],
) -> dict[str, object]:
    stream, profile_temperature = tabular_influent.influent(influent_state, influent_params)
    temperature = _temperature(config, profile_temperature, phase, time_h)
    influent = replace(stream, temperature_k=temperature + ZERO_CELSIUS)
    exogenous: dict[str, object] = {
        "influent": _stream_fields(influent),
        "q_underflow": actions["q_r"] + actions["q_w"],
        "influent_flow": influent.flow,
        "temperature": temperature,
        "temperature_k": temperature + ZERO_CELSIUS,
    }
    seen_actions: set[str] = set()
    for name, drive in config.drives.items():
        if isinstance(drive, Fixed):
            exogenous[f"drive_{name}"] = actions[name]
        elif isinstance(drive, Open):
            if drive.action in seen_actions:
                exogenous[f"drive_{name}"] = actions[name]
            else:
                seen_actions.add(drive.action)
    return exogenous


def _default_actions(config: BSM1Config) -> dict[str, jax.Array]:
    values: dict[str, jax.Array] = {}
    seen_actions: set[str] = set()
    for index, name in enumerate(HANDLES):
        drive = config.drives[name]
        if isinstance(drive, Open) and drive.action not in seen_actions:
            seen_actions.add(drive.action)
            values[drive.action] = jnp.asarray(OPEN_LOOP_HANDLES[index])
        elif isinstance(drive, Loop) and isinstance(drive.setpoint, Open):
            low = 0.0 if drive.setpoint.low is None else drive.setpoint.low
            high = 100.0 if drive.setpoint.high is None else drive.setpoint.high
            values[drive.setpoint.action] = jnp.asarray((low + high) / 2.0)
    return values


def _handle_values(config: BSM1Config, actions: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    values: dict[str, jax.Array] = {}
    for index, name in enumerate(HANDLES):
        drive = config.drives[name]
        if isinstance(drive, Fixed):
            values[name] = jnp.asarray(drive.value, jnp.float64)
        elif isinstance(drive, Open):
            values[name] = jnp.asarray(actions.get(drive.action, OPEN_LOOP_HANDLES[index]), jnp.float64)
        else:
            values[name] = jnp.asarray(drive.initial_output, jnp.float64)
    return values


def _stream_fields(stream: Stream) -> dict[str, jax.Array]:
    return {"flow": stream.flow, "components": stream.components, "temperature_k": stream.temperature_k, "pressure_pa": stream.pressure_pa}


def _scalar_bound(value: float | tuple[float, ...]) -> float:
    if isinstance(value, tuple):
        raise ValueError("BSM1 handle and setpoint actions must be scalar")
    return value


def _temperature(config: BSM1Config, profile_temperature: jax.Array, phase: jax.Array, time_h: jax.Array) -> jax.Array:
    match config.temperature:
        case InfluentTemperature():
            return profile_temperature
        case SeasonalTemperature(mean=mean, amplitude=amplitude, period_h=period_h, phase=configured_phase):
            start = phase if configured_phase is None else jnp.asarray(configured_phase)
            return mean + amplitude * jnp.sin(2.0 * jnp.pi * (time_h / period_h + start))
        case RecordedTemperature(series=series):
            values = jnp.asarray(series)
            position = jnp.mod(time_h + phase, values.size)
            lower = jnp.floor(position).astype(jnp.int32)
            fraction = position - lower
            upper = (lower + 1) % values.size
            return values[lower] * (1.0 - fraction) + values[upper] * fraction


def _observation(sensors: Mapping[str, jax.Array]) -> jax.Array:
    values = jnp.stack([sensors[name] for name in OBSERVATIONS]) / OBSERVATION_SCALES
    return values.astype(jnp.float32)


def _decision_metrics(
    start: Mapping[str, jax.Array], end: Mapping[str, jax.Array], config: BSM1Config
) -> dict[str, jax.Array]:
    duration_h = config.control_interval_h * config.decision_intervals
    duration_days = duration_h / 24.0
    delta = {name: end[name] - start[name] for name in end if name.endswith(("_m3", "_g", "_kg", "_h", "_kwh")) or name == "kla_h"}
    flow = delta["effluent_flow_m3"]
    load = delta["effluent_load_g"]
    average_components = load / jnp.maximum(flow, 1e-12)
    quality_values = average_components @ BSM1_LAYOUT.biology.composition_matrix(
        BSM1_LAYOUT.biology.kinetics_params
    )
    qualities = {name: quality_values[index] for index, name in enumerate(BIOLOGY_QUALITIES)}
    qualities["s_no"] = qualities["s_nox"]
    energy_ae = delta["aeration_kwh"] / duration_days
    energy_pe = delta["pumping_kwh"] / duration_days
    energy_me = delta["mixing_kwh"] / duration_days
    waste = delta["waste_solids_kg"]
    sludge_production = (end["solids_inventory_kg"] - start["solids_inventory_kg"] + waste) / duration_days
    return {
        "effluent_flow": flow / duration_h,
        "effluent_load": load / duration_h,
        **{f"effluent_{name}": value for name, value in qualities.items()},
        "effluent_quality": delta["effluent_quality_kg"] / duration_days,
        "aeration_energy": energy_ae,
        "pumping_energy": energy_pe,
        "mixing_energy": energy_me,
        "sludge_production": sludge_production,
        "sludge_wastage": waste / duration_days,
        "limit_violation": delta["limit_violation_h"] / duration_h,
        "kla": delta["kla_h"] / duration_h,
        "q_a": delta["q_a_m3"] / duration_h,
        "q_r": delta["q_r_m3"] / duration_h,
        "q_w": delta["q_w_m3"] / duration_h,
        "q_in": delta["influent_flow_m3"] / duration_h,
        "temperature": delta["temperature_h"] / duration_h,
        "operational_cost": energy_ae + energy_pe + energy_me + 5.0 * sludge_production,
    }


def _reward(info: Mapping[str, jax.Array], config: BSM1Config) -> jax.Array:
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
