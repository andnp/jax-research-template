from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus

from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig
from process_control_benchmarks.anaerobic_digester.model import build_anaerobic_digester_model
from process_control_benchmarks.anaerobic_digester.scenario import (
    AnaerobicDigesterScenarioParams,
    AnaerobicDigesterScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class AnaerobicDigesterMetrics:
    biogas_flow: jax.Array
    methane_fraction: jax.Array
    vfa: jax.Array
    ph: jax.Array
    temperature: jax.Array
    feed_cod: jax.Array
    alkalinity: jax.Array
    feed_flow: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype) -> AnaerobicDigesterMetrics:
        zero = jnp.zeros((), dtype=dtype)
        return cls(zero, zero, zero, zero, zero, zero, zero, zero)


@jax_dataclass
class AnaerobicDigesterEnvironmentScenario:
    scenario: AnaerobicDigesterScenarioState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: AnaerobicDigesterMetrics


@dataclass(frozen=True, eq=False)
class AnaerobicDigesterEnvironment:
    config: AnaerobicDigesterConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, AnaerobicDigesterScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "q_feed_max": jnp.asarray(self.config.q_feed_max),
                "feed_temperature": jnp.asarray(self.config.feed_temperature),
                "reward_w_biogas": jnp.asarray(self.config.reward_w_biogas),
                "reward_w_ch4": jnp.asarray(self.config.reward_w_ch4),
                "reward_w_vfa": jnp.asarray(self.config.reward_w_vfa),
                "reward_w_ph": jnp.asarray(self.config.reward_w_ph),
                "reward_w_heat": jnp.asarray(self.config.reward_w_heat),
                "vfa_limit": jnp.asarray(self.config.vfa_limit),
                "vfa_violation_cap": jnp.asarray(self.config.vfa_violation_cap),
                "ph_safe_low": jnp.asarray(self.config.ph_safe_low),
                "ph_safe_high": jnp.asarray(self.config.ph_safe_high),
            },
        )

    def reset(
        self, key: jax.Array, params: EnvParams[Params, AnaerobicDigesterScenarioParams]
    ) -> tuple[jax.Array, EnvState[Handle, AnaerobicDigesterEnvironmentScenario]]:
        scenario_key, model_key = split_step_keys(key)
        handle, sensors, status = self.model.init(
            model_key, params.model_params, initial_exogenous(params.scenario_params)
        )
        dtype = self.observation_space.dtype
        observation = _observation(sensors, self.config, dtype)
        scenario = AnaerobicDigesterEnvironmentScenario(
            scenario=initial_scenario_state(),
            initial_status=status,
            last_observation=observation,
            last_metrics=_metrics(sensors, dtype),
        )
        del scenario_key
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, AnaerobicDigesterEnvironmentScenario],
        action: jax.Array,
        params: EnvParams[Params, AnaerobicDigesterScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, AnaerobicDigesterEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (2,):
            raise ValueError(f"anaerobic-digester action must have shape (2,), got {action.shape}")
        action = jnp.clip(action, self.action_space.low, self.action_space.high).astype(self.observation_space.dtype)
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
            carry: IntervalCarry[Handle, AnaerobicDigesterEnvironmentScenario, AnaerobicDigesterMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, AnaerobicDigesterEnvironmentScenario, AnaerobicDigesterMetrics]:
            scenario_state, exogenous, _feed_cod = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.scenario,
                interval_key(interval_root_key, index),
            )
            next_handle, sensors, status = self.model.step(
                carry.handle,
                {
                    "feed_flow": self.config.q_feed_min + action[0] * (self.config.q_feed_max - self.config.q_feed_min),
                    "temperature_setpoint": self.config.t_min + action[1] * (self.config.t_max - self.config.t_min),
                },
                exogenous,
                interval_key(interval_root_key, index + 17),
                params.model_params,
            )
            observation = _observation(sensors, self.config, self.observation_space.dtype)
            metrics = _metrics(sensors, self.observation_space.dtype)
            next_scenario = replace(
                carry.scenario_state,
                scenario=scenario_state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            return IntervalProposal(next_handle, next_scenario, observation, _reward(metrics, params.constants), status, metrics)

        final = scan_intervals(initial, jnp.arange(1, dtype=jnp.int32), transition)
        done = ~final.active
        next_state = EnvState(
            handle=final.handle,
            scenario_state=final.scenario_state,
            time_index=state.time_index + 1,
            episode_step=state.episode_step + 1,
        )
        info = _step_info(final.status, final.metrics, final.observation, done)
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_anaerobic_digester_environment(config: AnaerobicDigesterConfig | None = None) -> AnaerobicDigesterEnvironment:
    selected = AnaerobicDigesterConfig() if config is None else config
    return AnaerobicDigesterEnvironment(
        selected,
        build_anaerobic_digester_model(selected),
        BoundedArraySpace((7,), (0.0,) * 7, (1.0,) * 7),
        BoundedArraySpace((2,), (0.0, 0.0), (1.0, 1.0)),
    )


def _observation(sensors: Mapping[str, jax.Array], config: AnaerobicDigesterConfig, dtype: jnp.dtype) -> jax.Array:
    values = jnp.stack(
        (
            sensors["biogas_flow"],
            sensors["methane_fraction"],
            sensors["vfa"],
            sensors["ph"],
            sensors["temperature"],
            sensors["feed_cod"],
            sensors["alkalinity"],
        )
    )
    source_high = jnp.asarray(
        (config.biogas_range_high, 1.0, 1_000.0, 9.0, 45.0, 50_000.0, 5_000.0)
    )
    return normalize_observation(values, jnp.zeros((7,)), source_high, jnp.zeros((7,)), jnp.ones((7,)), dtype)


def _metrics(sensors: Mapping[str, jax.Array], dtype: jnp.dtype) -> AnaerobicDigesterMetrics:
    return AnaerobicDigesterMetrics(
        biogas_flow=sensors["biogas_flow_ideal"].astype(dtype),
        methane_fraction=sensors["methane_fraction"].astype(dtype),
        vfa=sensors["vfa_ideal"].astype(dtype),
        ph=sensors["ph_ideal"].astype(dtype),
        temperature=sensors["temperature"].astype(dtype),
        feed_cod=sensors["feed_cod"].astype(dtype),
        alkalinity=sensors["alkalinity"].astype(dtype),
        feed_flow=sensors["feed_flow"].astype(dtype),
    )


def _reward(
    metrics: AnaerobicDigesterMetrics,
    constants: Mapping[str, jax.Array],
) -> jax.Array:
    vfa_violation = jnp.clip(
        metrics.vfa - constants["vfa_limit"], 0.0, constants["vfa_violation_cap"] * constants["vfa_limit"]
    )
    ph_low = jnp.maximum(constants["ph_safe_low"] - metrics.ph, 0.0)
    ph_high = jnp.maximum(metrics.ph - constants["ph_safe_high"], 0.0)
    heat = (metrics.feed_flow / constants["q_feed_max"]) * (metrics.temperature - constants["feed_temperature"]) / 20.0
    return (
        constants["reward_w_biogas"] * metrics.biogas_flow / 2_000.0
        + constants["reward_w_ch4"] * metrics.methane_fraction
        - constants["reward_w_vfa"] * (vfa_violation / constants["vfa_limit"]) ** 2
        - constants["reward_w_ph"] * (ph_low + ph_high) ** 2
        - constants["reward_w_heat"] * heat
    )


def _step_info(
    status: StepStatus, metrics: AnaerobicDigesterMetrics, observation: jax.Array, done: jax.Array
) -> dict[str, jax.Array]:
    return {
        "terminal_observation": observation,
        **status_info(status, jnp.asarray(False)),
        "done": done,
        "biogas_flow": metrics.biogas_flow,
        "methane_fraction": metrics.methane_fraction,
        "vfa": metrics.vfa,
        "ph": metrics.ph,
        "temperature": metrics.temperature,
        "feed_cod": metrics.feed_cod,
        "alkalinity": metrics.alkalinity,
        "feed_flow": metrics.feed_flow,
    }
