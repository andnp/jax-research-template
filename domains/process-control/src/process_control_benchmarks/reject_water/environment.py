from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.diurnal_source import DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as reset_source

from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
from process_control_benchmarks.reject_water.config import RejectWaterConfig
from process_control_benchmarks.reject_water.model import build_reject_water_model
from process_control_benchmarks.reject_water.scenario import (
    RejectWaterScenarioParams,
    advance_scenario,
    default_scenario_params,
    exogenous,
)
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class RejectWaterMetrics:
    measured_nh4: jax.Array
    tank_volume: jax.Array
    main_flow: jax.Array
    reject_flow: jax.Array
    overflow_flow: jax.Array
    nh4_cost: jax.Array
    overflow_cost: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype):
        zero = jnp.zeros((), dtype=dtype)
        return cls(zero, zero, zero, zero, zero, zero, zero)


@jax_dataclass
class RejectWaterScenarioState:
    step_count: jax.Array
    source_state: DiurnalSourceState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: RejectWaterMetrics


@dataclass(frozen=True, eq=False)
class RejectWaterEnvironment:
    config: RejectWaterConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, RejectWaterScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "nh4_limit": jnp.asarray(self.config.nh4_limit),
                "reward_w_nh4": jnp.asarray(self.config.reward_w_nh4),
                "reward_w_overflow": jnp.asarray(self.config.reward_w_overflow),
            },
        )

    def reset(
        self,
        key: jax.Array,
        params: EnvParams[Params, RejectWaterScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, RejectWaterScenarioState]]:
        scenario_key, model_key = split_step_keys(key)
        scenario = params.scenario_params
        handle, sensors, status = self.model.init(model_key, params.model_params, exogenous(scenario, scenario.mean_flow))
        dtype = self.observation_space.dtype
        observation = _observation(sensors, sensors["main_flow"], jnp.asarray(0.0), self.config, dtype)
        scenario_state = RejectWaterScenarioState(
            step_count=jnp.asarray(0, dtype=jnp.int32),
            source_state=reset_source(scenario_key),
            initial_status=status,
            last_observation=observation,
            last_metrics=_metrics(sensors, params.constants, scenario.reject_production, dtype),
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
        state: EnvState[Handle, RejectWaterScenarioState],
        action: jax.Array,
        params: EnvParams[Params, RejectWaterScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, RejectWaterScenarioState], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (1,):
            raise ValueError(f"reject-water action must have shape (1,), got {action.shape}")
        fraction = jnp.clip(action[0], self.action_space.low[0], self.action_space.high[0])
        dtype = self.observation_space.dtype
        interval_root_key, reset_key = split_step_keys(key)
        scenario_state = state.scenario_state
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=scenario_state,
            reward_sum=jnp.zeros((), dtype=dtype),
            active=(scenario_state.initial_status.integration_status == AdvanceStatus.SUCCESS)
            & ~scenario_state.initial_status.held_last_good,
            status=scenario_state.initial_status,
            observation=scenario_state.last_observation,
            metrics=scenario_state.last_metrics,
        )

        def transition(
            carry: IntervalCarry[Handle, RejectWaterScenarioState, RejectWaterMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, RejectWaterScenarioState, RejectWaterMetrics]:
            step_key = interval_key(interval_root_key, index)
            current = carry.scenario_state
            advance = advance_scenario(
                self.config, params.scenario_params, current.source_state, current.step_count, interval_key(step_key, jnp.asarray(3))
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {"reject_flow": fraction * self.config.q_reject_max},
                advance.exogenous,
                interval_key(step_key, jnp.asarray(17)),
                params.model_params,
            )
            time_of_day = diurnal_phase(current.step_count, self.config.steps_per_day, self.config.steps_per_day)
            observation = _observation(sensors, current.last_metrics.main_flow, time_of_day, self.config, dtype)
            metrics = _metrics(sensors, params.constants, params.scenario_params.reject_production, dtype)
            next_scenario_state = replace(
                current,
                step_count=current.step_count + 1,
                source_state=advance.source_state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            reward = -(metrics.nh4_cost + metrics.overflow_cost)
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


def make_reject_water_environment(config: RejectWaterConfig | None = None) -> RejectWaterEnvironment:
    selected = RejectWaterConfig() if config is None else config
    model = build_reject_water_model(selected)
    observation_space = BoundedArraySpace((6,), (0.0, 0.0, 0.0, 0.0, 0.0, -1.0), (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    action_space = BoundedArraySpace((1,), (0.0,), (1.0,))
    return RejectWaterEnvironment(selected, model, observation_space, action_space)


def _observation(
    sensors: Mapping[str, jax.Array],
    previous_main_flow: jax.Array,
    time_of_day: jax.Array,
    config: RejectWaterConfig,
    dtype: jnp.dtype,
) -> jax.Array:
    main_flow = sensors["main_flow"]
    flow_change = jnp.clip((main_flow - previous_main_flow) / config.mean_flow, -1.0, 1.0)
    return jnp.stack(
        (
            sensors["nh4"] / config.nh4_range_high,
            sensors["tank_volume"] / config.reject_tank_max,
            time_of_day,
            (main_flow - config.min_flow) / (config.max_flow - config.min_flow),
            sensors["reject_flow"] / config.q_reject_max,
            flow_change,
        )
    ).astype(dtype)


def _metrics(
    sensors: Mapping[str, jax.Array],
    constants: Mapping[str, jax.Array],
    reject_production: jax.Array,
    dtype: jnp.dtype,
) -> RejectWaterMetrics:
    limit = constants["nh4_limit"]
    violation = jnp.maximum(sensors["nh4_ideal"] - limit, 0.0)
    return RejectWaterMetrics(
        measured_nh4=sensors["nh4"].astype(dtype),
        tank_volume=sensors["tank_volume"].astype(dtype),
        main_flow=sensors["main_flow"].astype(dtype),
        reject_flow=sensors["reject_flow"].astype(dtype),
        overflow_flow=sensors["overflow_flow"].astype(dtype),
        nh4_cost=(constants["reward_w_nh4"] * jnp.square(violation / limit)).astype(dtype),
        overflow_cost=(constants["reward_w_overflow"] * sensors["overflow_flow"] / reject_production).astype(dtype),
    )


def _step_info(
    status: StepStatus, metrics: RejectWaterMetrics, observation: jax.Array, time_limit: jax.Array, done: jax.Array
) -> dict[str, jax.Array]:
    return {
        "terminal_observation": observation,
        **status_info(status, time_limit),
        "done": done,
        "measured_nh4": metrics.measured_nh4,
        "tank_volume": metrics.tank_volume,
        "main_flow": metrics.main_flow,
        "reject_flow": metrics.reject_flow,
        "overflow_flow": metrics.overflow_flow,
    }
