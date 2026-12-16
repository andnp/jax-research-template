from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.model import build_dewatering_model
from process_control_benchmarks.dewatering.scenario import (
    DewateringScenarioParams,
    DewateringScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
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
class DewateringMetrics:
    dryness: jax.Array
    filtrate_tss: jax.Array
    filtrate_ideal: jax.Array
    polymer_dose: jax.Array
    tank_tss: jax.Array
    tank_level: jax.Array
    throughput: jax.Array
    cake_flow: jax.Array
    filtrate_flow: jax.Array
    overflow: jax.Array
    cake_solids: jax.Array
    filtrate_solids: jax.Array
    overflow_volume: jax.Array
    cost: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype) -> DewateringMetrics:
        zero = jnp.zeros((), dtype=dtype)
        return cls(zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero)


@jax_dataclass
class DewateringEnvironmentScenario:
    scenario: DewateringScenarioState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: DewateringMetrics
    feed_tss: jax.Array
    inflow: jax.Array
    polymer_demand: jax.Array


@dataclass(frozen=True, eq=False)
class DewateringEnvironment:
    config: DewateringConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, DewateringScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "polymer_cost": jnp.asarray(self.config.polymer_cost),
                "disposal_cost": jnp.asarray(self.config.disposal_cost),
                "haul_cost": jnp.asarray(self.config.haul_cost),
                "recycle_cost": jnp.asarray(self.config.recycle_cost),
                "cost_scale": jnp.asarray(self.config.cost_scale * self.config.dt_h),
                "reward_w_filtrate": jnp.asarray(self.config.reward_w_filtrate),
                "filtrate_limit": jnp.asarray(self.config.filtrate_limit),
                "tank_volume_max": jnp.asarray(self.config.tank_volume_max),
            },
        )

    def reset(
        self, key: jax.Array, params: EnvParams[Params, DewateringScenarioParams]
    ) -> tuple[jax.Array, EnvState[Handle, DewateringEnvironmentScenario]]:
        scenario_key, model_key = split_step_keys(key)
        scenario_params = params.scenario_params
        handle, sensors, status = self.model.init(
            model_key, params.model_params, initial_exogenous(scenario_params)
        )
        dtype = self.observation_space.dtype
        observation = _observation(sensors, self.config, dtype)
        metrics = _metrics(sensors, params.constants, dtype)
        scenario = DewateringEnvironmentScenario(
            scenario=initial_scenario_state(),
            initial_status=status,
            last_observation=observation,
            last_metrics=metrics,
            feed_tss=scenario_params.feed_tss_mean,
            inflow=scenario_params.q_in_mean,
            polymer_demand=jnp.asarray(1.0),
        )
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, DewateringEnvironmentScenario],
        action: jax.Array,
        params: EnvParams[Params, DewateringScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, DewateringEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (2,):
            raise ValueError(f"dewatering action must have shape (2,), got {action.shape}")
        action = jnp.clip(action, jnp.asarray(self.action_space.low), jnp.asarray(self.action_space.high))
        action = jnp.asarray(action, dtype=self.observation_space.dtype)
        interval_root_key, reset_key = split_step_keys(key)
        scenario = state.scenario_state
        initial = IntervalCarry(
            handle=state.handle,
            scenario_state=scenario,
            reward_sum=jnp.zeros((), dtype=self.observation_space.dtype),
            active=(scenario.initial_status.integration_status == AdvanceStatus.SUCCESS)
            & ~scenario.initial_status.held_last_good,
            status=scenario.initial_status,
            observation=scenario.last_observation,
            metrics=scenario.last_metrics,
        )

        def transition(
            carry: IntervalCarry[Handle, DewateringEnvironmentScenario, DewateringMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, DewateringEnvironmentScenario, DewateringMetrics]:
            advance = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.scenario,
                interval_key(interval_root_key, index),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {
                    "polymer_dose": action[0] * self.config.dose_max,
                    "belt_flow": action[1] * self.config.press.max_throughput,
                },
                advance.exogenous,
                interval_key(interval_root_key, index + 17),
                params.model_params,
            )
            observation = _observation(sensors, self.config, self.observation_space.dtype)
            metrics = _metrics(sensors, params.constants, self.observation_space.dtype)
            next_scenario = replace(
                carry.scenario_state,
                scenario=advance.state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
                feed_tss=advance.feed_tss,
                inflow=advance.inflow,
                polymer_demand=jnp.exp(advance.state.log_polymer_demand),
            )
            reward = _reward(metrics, params.constants)
            return IntervalProposal(next_handle, next_scenario, observation, reward, status, metrics)

        final = scan_intervals(initial, jnp.arange(1, dtype=jnp.int32), transition)
        done = ~final.active
        next_state = EnvState(
            handle=final.handle,
            scenario_state=final.scenario_state,
            time_index=state.time_index + 1,
            episode_step=state.episode_step + 1,
        )
        info = _step_info(final.status, final.metrics, final.observation, final.scenario_state, done, self.config.dt_h)
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_dewatering_environment(config: DewateringConfig | None = None) -> DewateringEnvironment:
    selected = DewateringConfig() if config is None else config
    model = build_dewatering_model(selected)
    observation_space = BoundedArraySpace((6,), (0.0,) * 6, (1.0,) * 6)
    action_space = BoundedArraySpace((2,), (0.0, 0.0), (1.0, 1.0))
    return DewateringEnvironment(selected, model, observation_space, action_space)


def _observation(sensors: Mapping[str, jax.Array], config: DewateringConfig, dtype: jnp.dtype) -> jax.Array:
    values = jnp.stack(
        (
            sensors["dryness"],
            sensors["filtrate_tss"],
            sensors["throughput"],
            sensors["polymer_dose"],
            sensors["tank_tss"],
            sensors["tank_volume"],
        )
    )
    source_high = jnp.asarray(
        (
            config.press.max_dryness,
            config.filtrate_range_high,
            config.press.max_throughput,
            config.dose_max,
            config.feed_tss_max,
            config.tank_volume_max,
        )
    )
    return normalize_observation(values, jnp.zeros((6,)), source_high, jnp.zeros((6,)), jnp.ones((6,)), dtype)


def _metrics(sensors: Mapping[str, jax.Array], constants: Mapping[str, jax.Array], dtype: jnp.dtype) -> DewateringMetrics:
    cake_solids = sensors["cake_flow"] * sensors["dryness_ideal"] * 1e3
    filtrate_solids = sensors["filtrate_ideal"] * sensors["filtrate_flow"] / 1e3
    polymer_cost = constants["polymer_cost"] * sensors["polymer_mass"]
    disposal_cost = constants["disposal_cost"] * sensors["cake_volume"]
    haul_cost = constants["haul_cost"] * sensors["overflow_volume"]
    recycle_cost = constants["recycle_cost"] * sensors["filtrate_solids_kg"]
    cost = polymer_cost + disposal_cost + haul_cost + recycle_cost
    return DewateringMetrics(
        dryness=sensors["dryness"].astype(dtype),
        filtrate_tss=sensors["filtrate_tss"].astype(dtype),
        filtrate_ideal=sensors["filtrate_ideal"].astype(dtype),
        polymer_dose=sensors["polymer_dose"].astype(dtype),
        tank_tss=sensors["tank_tss"].astype(dtype),
        tank_level=(sensors["tank_volume"] / constants["tank_volume_max"]).astype(dtype),
        throughput=sensors["throughput"].astype(dtype),
        cake_flow=sensors["cake_flow"].astype(dtype),
        filtrate_flow=sensors["filtrate_flow"].astype(dtype),
        overflow=sensors["overflow"].astype(dtype),
        cake_solids=cake_solids.astype(dtype),
        filtrate_solids=filtrate_solids.astype(dtype),
        overflow_volume=sensors["overflow_volume"].astype(dtype),
        cost=cost.astype(dtype),
    )


def _reward(metrics: DewateringMetrics, constants: Mapping[str, jax.Array]) -> jax.Array:
    violation = jnp.maximum(metrics.filtrate_ideal - constants["filtrate_limit"], 0.0)
    return -(
        metrics.cost / constants["cost_scale"]
        + constants["reward_w_filtrate"] * jnp.square(violation / constants["filtrate_limit"])
    )


def _step_info(
    status: StepStatus,
    metrics: DewateringMetrics,
    observation: jax.Array,
    scenario: DewateringEnvironmentScenario,
    done: jax.Array,
    dt_h: float,
) -> dict[str, jax.Array]:
    time_limit = jnp.asarray(False)
    return {
        "terminal_observation": observation,
        **status_info(status, time_limit),
        "done": done,
        "dryness": metrics.dryness,
        "filtrate_tss": metrics.filtrate_tss,
        "filtrate_ideal": metrics.filtrate_ideal,
        "polymer_dose": metrics.polymer_dose,
        "tank_tss": metrics.tank_tss,
        "tank_level": metrics.tank_level,
        "throughput": metrics.throughput,
        "q_filtrate": metrics.filtrate_flow,
        "polymer_demand": scenario.polymer_demand,
        "inflow": scenario.inflow,
        "inflow_tss": scenario.feed_tss,
        "overflow": metrics.overflow,
        "overflow_volume": metrics.overflow_volume,
        "cake_solids": metrics.cake_solids,
        "cost": metrics.cost,
        "filtrate_solids": metrics.filtrate_solids,
    }
