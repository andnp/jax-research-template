from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.disturbances.events import DisturbanceSchedule
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.scenarios.diurnal_source import DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as reset_source

from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.model import build_chlorine_model, flow_ceiling
from process_control_benchmarks.chlorine.scenario import (
    ChlorineScenarioParams,
    advance_scenario,
    default_scenario_params,
    disturbance_schedule,
    initial_exogenous,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, initial_status, status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    interval_key,
    scan_intervals,
    split_step_keys,
)
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class ChlorineMetrics:
    measured_residual: jax.Array
    measured_flow: jax.Array
    realized_dose: jax.Array
    tracking_cost: jax.Array
    quality_cost: jax.Array
    dose_cost: jax.Array
    dose_movement_cost: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype):
        zero = jnp.zeros((), dtype=dtype)
        return cls(zero, zero, zero, zero, zero, zero, zero)


@jax_dataclass
class ChlorineScenarioState:
    step_count: jax.Array
    source_state: DiurnalSourceState
    disturbance_schedule: DisturbanceSchedule
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: ChlorineMetrics


@dataclass(frozen=True, eq=False)
class ChlorineEnvironment:
    config: ChlorineBenchmarkConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, ChlorineScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "target_residual": jnp.asarray(self.config.target_residual),
                "quality_floor": jnp.asarray(self.config.quality_floor),
                "dose_cost_weight": jnp.asarray(self.config.dose_cost_weight),
                "dose_movement_weight": jnp.asarray(self.config.dose_movement_weight),
                "dose_low": jnp.asarray(self.config.pump_min_dose),
                "dose_range": jnp.asarray(self.config.pump_max_dose - self.config.pump_min_dose),
            },
        )

    def reset(
        self,
        key: jax.Array,
        params: EnvParams[Params, ChlorineScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, ChlorineScenarioState]]:
        scenario_key, model_key = split_step_keys(key)
        scenario_state = ChlorineScenarioState(
            step_count=jnp.asarray(0, dtype=jnp.int32),
            source_state=reset_source(scenario_key),
            disturbance_schedule=disturbance_schedule(self.config),
            initial_status=initial_status(),
            last_observation=jnp.zeros(self.observation_space.shape, dtype=self.observation_space.dtype),
            last_metrics=ChlorineMetrics.zeros(self.observation_space.dtype),
        )
        handle, sensors, status = self.model.init(model_key, params.model_params, initial_exogenous(params.scenario_params))
        observation = _observation(sensors, self.config, self.observation_space.dtype, flow_ceiling(self.config))
        metrics = _metrics(
            sensors,
            jnp.asarray(0.0),
            params.constants,
            self.observation_space.dtype,
        )
        scenario_state = replace(
            scenario_state,
            initial_status=status,
            last_observation=observation,
            last_metrics=metrics,
        )
        return observation, EnvState(
            handle=handle,
            scenario_state=scenario_state,
            time_index=jnp.asarray(0, dtype=jnp.int32),
            episode_step=jnp.asarray(0, dtype=jnp.int32),
        )

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, ChlorineScenarioState],
        action: jax.Array,
        params: EnvParams[Params, ChlorineScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, ChlorineScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (1,):
            raise ValueError(f"chlorine action must have shape (1,), got {action.shape}")
        action_low, action_high = self.action_space.low, self.action_space.high
        action = jnp.clip(action, jnp.asarray(action_low), jnp.asarray(action_high))
        action_name = "dose" if self.config.controller_mode == "direct" else "residual_setpoint"
        interval_root_key, reset_key = split_step_keys(key)
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=state.scenario_state,
            reward_sum=jnp.zeros((), dtype=self.observation_space.dtype),
            active=(state.scenario_state.initial_status.integration_status == AdvanceStatus.SUCCESS)
            & ~state.scenario_state.initial_status.held_last_good,
            status=state.scenario_state.initial_status,
            observation=state.scenario_state.last_observation,
            metrics=state.scenario_state.last_metrics,
        )

        def transition(
            carry: IntervalCarry[Handle, ChlorineScenarioState, ChlorineMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, ChlorineScenarioState, ChlorineMetrics]:
            step_key = interval_key(interval_root_key, index)
            next_scenario = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.source_state,
                carry.scenario_state.disturbance_schedule,
                carry.scenario_state.step_count,
                interval_key(step_key, 3),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {action_name: action[0]},
                next_scenario.exogenous,
                interval_key(step_key, 17),
                params.model_params,
            )
            start_sensors = sensors | {"residual": carry.scenario_state.last_metrics.measured_residual}
            observation = _observation(
                start_sensors, self.config, self.observation_space.dtype, flow_ceiling(self.config)
            )
            metrics = _metrics(
                start_sensors,
                carry.scenario_state.last_metrics.realized_dose,
                params.constants,
                self.observation_space.dtype,
            )
            next_metrics = _metrics(
                sensors,
                carry.scenario_state.last_metrics.realized_dose,
                params.constants,
                self.observation_space.dtype,
            )
            next_scenario_state = replace(
                carry.scenario_state,
                step_count=carry.scenario_state.step_count + 1,
                source_state=next_scenario.source_state,
                initial_status=status,
                last_observation=observation,
                last_metrics=next_metrics,
            )
            reward = _reward(metrics, self.config)
            return IntervalProposal(next_handle, next_scenario_state, observation, reward, status, metrics)

        final = scan_intervals(initial, jnp.arange(self.config.decision_intervals, dtype=jnp.int32), transition)
        time_limit = jnp.asarray(False)
        done = ~final.active | time_limit
        next_state = EnvState(
            handle=final.handle,
            scenario_state=final.scenario_state,
            time_index=state.time_index + self.config.decision_intervals,
            episode_step=state.episode_step + 1,
        )
        info = _step_info(final.status, final.metrics, final.observation, time_limit, done)
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_chlorine_environment(config: ChlorineBenchmarkConfig | None = None) -> ChlorineEnvironment:
    selected = ChlorineBenchmarkConfig() if config is None else config
    model = build_chlorine_model(selected)
    action_low, action_high = (
        (selected.pump_min_dose, selected.pump_max_dose)
        if selected.controller_mode == "direct"
        else (selected.controller.setpoint_min, selected.controller.setpoint_max)
    )
    observation_space = BoundedArraySpace((4,), (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0))
    action_space = BoundedArraySpace((1,), (action_low,), (action_high,))
    return ChlorineEnvironment(selected, model, observation_space, action_space)


def _observation(
    sensors: Mapping[str, jax.Array], config: ChlorineBenchmarkConfig, dtype: jnp.dtype, flow_high: float
) -> jax.Array:
    values = jnp.stack(
        (
            sensors["realized_dose"],
            sensors["residual"],
            jnp.asarray(config.target_residual),
            sensors["flow"],
        )
    )
    source_low = jnp.asarray((config.pump_min_dose, 0.0, 0.0, 0.0))
    source_high = jnp.asarray((config.pump_max_dose, config.residual_range_high, config.residual_range_high, flow_high))
    return normalize_observation(values, source_low, source_high, jnp.zeros((4,)), jnp.ones((4,)), dtype)


def _metrics(
    sensors: Mapping[str, jax.Array],
    previous_dose: jax.Array,
    constants: Mapping[str, jax.Array],
    dtype: jnp.dtype,
) -> ChlorineMetrics:
    dose = sensors["realized_dose"].astype(dtype)
    tracking_cost = jnp.square(sensors["residual"] - constants["target_residual"])
    quality_cost = jnp.square(jnp.maximum(constants["quality_floor"] - sensors["residual"], 0.0))
    dose_range = constants["dose_range"]
    normalized_dose = (dose - constants["dose_low"]) / dose_range
    normalized_change = (dose - previous_dose.astype(dtype)) / dose_range
    return ChlorineMetrics(
        measured_residual=sensors["residual"].astype(dtype),
        measured_flow=sensors["flow"].astype(dtype),
        realized_dose=dose,
        tracking_cost=tracking_cost.astype(dtype),
        quality_cost=quality_cost.astype(dtype),
        dose_cost=(constants["dose_cost_weight"] * jnp.square(normalized_dose)).astype(dtype),
        dose_movement_cost=(constants["dose_movement_weight"] * jnp.square(normalized_change)).astype(dtype),
    )


def _reward(metrics: ChlorineMetrics, config: ChlorineBenchmarkConfig) -> jax.Array:
    cost = (
        metrics.tracking_cost
        if config.reward_profile == "tracking"
        else metrics.quality_cost + metrics.dose_cost + metrics.dose_movement_cost
    )
    return -cost


def _step_info(status: StepStatus, metrics: ChlorineMetrics, observation: jax.Array, time_limit: jax.Array, done: jax.Array):
    return {
        "terminal_observation": observation,
        **status_info(status, time_limit),
        "done": done,
        "measured_residual": metrics.measured_residual,
        "measured_flow": metrics.measured_flow,
        "realized_dose": metrics.realized_dose,
    }
