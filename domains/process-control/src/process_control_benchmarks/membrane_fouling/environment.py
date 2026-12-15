from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
from process_control_benchmarks.membrane_fouling.config import MembraneFoulingConfig
from process_control_benchmarks.membrane_fouling.model import build_membrane_model
from process_control_benchmarks.membrane_fouling.scenario import (
    MembraneScenarioParams,
    MembraneScenarioState,
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)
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
class MembraneMetrics:
    tmp: jax.Array
    sensed_tmp: jax.Array
    permeate_flow: jax.Array
    permeate_volume_total_m3: jax.Array
    pumping_energy_total_kwh: jax.Array
    permeate_volume_m3: jax.Array
    pumping_energy_kwh: jax.Array
    feed_tss: jax.Array
    permeate_tss: jax.Array
    demand: jax.Array
    backwash_time: jax.Array
    cip_time: jax.Array
    flux: jax.Array
    air_scour: jax.Array
    backwash_age: jax.Array
    cip_remaining: jax.Array
    backwash_active_h: jax.Array
    cip_active_h: jax.Array

    @classmethod
    def zeros(cls, dtype: jnp.dtype) -> MembraneMetrics:
        zero = jnp.zeros((), dtype=dtype)
        return cls(
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
        )


@jax_dataclass
class MembraneEnvironmentScenario:
    scenario: MembraneScenarioState
    initial_status: StepStatus
    last_observation: jax.Array
    last_metrics: MembraneMetrics


@dataclass(frozen=True, eq=False)
class MembraneFoulingEnvironment:
    config: MembraneFoulingConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, MembraneScenarioParams]:
        return EnvParams(
            model_params=self.model.default_params(),
            scenario_params=default_scenario_params(self.config),
            constants={
                "q_capacity": jnp.asarray(self.config.flux_max * self.config.membrane.area),
                "water_value": jnp.asarray(self.config.water_value),
                "electricity_price": jnp.asarray(self.config.electricity_price),
                "scour_kw_per_m2": jnp.asarray(self.config.scour_kw_per_m2),
                "backwash_water_price": jnp.asarray(self.config.backwash_water_price),
                "cip_chemical_cost": jnp.asarray(self.config.cip_chemical_cost),
                "cip_duration": jnp.asarray(self.config.membrane.forced_cip_duration or 1.0),
                "tmp_target": jnp.asarray(self.config.tmp_target),
                "tmp_max": jnp.asarray(self.config.membrane.max_tmp),
            },
        )

    def reset(
        self, key: jax.Array, params: EnvParams[Params, MembraneScenarioParams]
    ) -> tuple[jax.Array, EnvState[Handle, MembraneEnvironmentScenario]]:
        _, model_key = split_step_keys(key)
        handle, sensors, status = self.model.init(
            model_key, params.model_params, initial_exogenous(params.scenario_params)
        )
        metrics = _metrics(sensors, MembraneMetrics.zeros(self.observation_space.dtype), self.config, self.observation_space.dtype)
        metrics = replace(
            metrics,
            demand=jnp.asarray(
                self.config.flux_max
                * self.config.membrane.area
                * (self.config.demand_mean - self.config.demand_amplitude),
                dtype=self.observation_space.dtype,
            ),
            backwash_age=jnp.asarray(0.0, dtype=self.observation_space.dtype),
        )
        observation = _observation(metrics, self.config, self.observation_space.dtype)
        scenario = MembraneEnvironmentScenario(initial_scenario_state(), status, observation, metrics)
        return observation, EnvState(handle, scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, MembraneEnvironmentScenario],
        action: jax.Array,
        params: EnvParams[Params, MembraneScenarioParams],
    ) -> tuple[jax.Array, EnvState[Handle, MembraneEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (3,):
            raise ValueError(f"membrane action must have shape (3,), got {action.shape}")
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
            carry: IntervalCarry[Handle, MembraneEnvironmentScenario, MembraneMetrics], index: jax.Array
        ) -> IntervalProposal[Handle, MembraneEnvironmentScenario, MembraneMetrics]:
            advance = advance_scenario(
                self.config,
                params.scenario_params,
                carry.scenario_state.scenario,
                interval_key(interval_root_key, index),
            )
            model_action = {
                "flux": self.config.flux_min + action[0] * (self.config.flux_max - self.config.flux_min),
                "air_scour": action[1],
                "backwash": action[2],
            }
            next_handle, sensors, status = self.model.step(
                carry.handle,
                model_action,
                advance.exogenous,
                interval_key(interval_root_key, index + 17),
                params.model_params,
            )
            metrics = _metrics(sensors, carry.scenario_state.last_metrics, self.config, self.observation_space.dtype)
            metrics = replace(metrics, demand=advance.demand.astype(self.observation_space.dtype))
            observation = _observation(metrics, self.config, self.observation_space.dtype)
            next_scenario = replace(
                carry.scenario_state,
                scenario=advance.state,
                initial_status=status,
                last_observation=observation,
                last_metrics=metrics,
            )
            reward = _reward(metrics, params.constants, self.config)
            return IntervalProposal(next_handle, next_scenario, observation, reward, status, metrics)

        final = scan_intervals(initial, jnp.arange(1, dtype=jnp.int32), transition)
        horizon = state.episode_step + 1 >= self.config.horizon_steps
        done = ~final.active | horizon
        next_state = EnvState(
            final.handle,
            final.scenario_state,
            state.time_index + 1,
            state.episode_step + 1,
        )
        info = status_info(final.status, horizon) | _step_info(final.metrics, done) | {"terminal_observation": final.observation}
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_membrane_fouling_environment(config: MembraneFoulingConfig | None = None) -> MembraneFoulingEnvironment:
    selected = MembraneFoulingConfig() if config is None else config
    return MembraneFoulingEnvironment(
        selected,
        build_membrane_model(selected),
        BoundedArraySpace((7,), (0.0,) * 7, (1.0,) * 7),
        BoundedArraySpace((3,), (0.0,) * 3, (1.0,) * 3),
    )


def _metrics(
    sensors: Mapping[str, jax.Array], previous: MembraneMetrics, config: MembraneFoulingConfig, dtype: jnp.dtype
) -> MembraneMetrics:
    backwash_delta = jnp.maximum(sensors["backwash_time"] - previous.backwash_time, 0.0)
    cip_delta = jnp.maximum(sensors["cip_time"] - previous.cip_time, 0.0)
    permeate_volume = jnp.maximum(sensors["permeate_volume"] - previous.permeate_volume_total_m3, 0.0)
    pumping_energy = jnp.maximum(sensors["pumping_energy"] - previous.pumping_energy_total_kwh, 0.0)
    cip_duration = config.membrane.forced_cip_duration or 1.0
    backwash_age = jnp.where(backwash_delta > 0.0, 0.0, previous.backwash_age + config.dt_h)
    cip_remaining = jnp.where(cip_delta > 0.0, jnp.maximum(cip_duration - cip_delta, 0.0), jnp.maximum(previous.cip_remaining - config.dt_h, 0.0))
    return MembraneMetrics(
        sensors["tmp_ideal"].astype(dtype),
        sensors["tmp"].astype(dtype),
        sensors["permeate_flow"].astype(dtype),
        sensors["permeate_volume"].astype(dtype),
        sensors["pumping_energy"].astype(dtype),
        permeate_volume.astype(dtype),
        pumping_energy.astype(dtype),
        sensors["feed_tss"].astype(dtype),
        sensors["permeate_tss"].astype(dtype),
        previous.demand,
        sensors["backwash_time"].astype(dtype),
        sensors["cip_time"].astype(dtype),
        sensors["flux"].astype(dtype),
        sensors["air_scour"].astype(dtype),
        backwash_age.astype(dtype),
        cip_remaining.astype(dtype),
        backwash_delta.astype(dtype),
        cip_delta.astype(dtype),
    )


def _observation(metrics: MembraneMetrics, config: MembraneFoulingConfig, dtype: jnp.dtype) -> jax.Array:
    values = jnp.stack(
        (
            metrics.sensed_tmp,
            metrics.permeate_flow,
            metrics.air_scour,
            metrics.backwash_age,
            metrics.feed_tss,
            metrics.demand,
            metrics.cip_remaining,
        )
    )
    highs = jnp.asarray(
        (
            config.membrane.max_tmp,
            config.flux_max * config.membrane.area,
            1.0,
            config.bw_age_ref_h,
            config.feed_tss_max,
            config.flux_max * config.membrane.area,
            config.membrane.forced_cip_duration or 1.0,
        )
    )
    return normalize_observation(values, jnp.zeros((7,)), highs, jnp.zeros((7,)), jnp.ones((7,)), dtype)


def _reward(metrics: MembraneMetrics, constants: Mapping[str, jax.Array], config: MembraneFoulingConfig) -> jax.Array:
    capacity = constants["q_capacity"]
    reference_value = constants["water_value"] * capacity * config.dt_h
    scour_power = constants["scour_kw_per_m2"] * config.membrane.area * metrics.air_scour
    backwash_water = config.membrane.bw_flux_ratio * capacity * metrics.backwash_active_h
    cip_cost = constants["cip_chemical_cost"] * metrics.cip_active_h / constants["cip_duration"]
    operating_cost = (
        constants["electricity_price"] * metrics.pumping_energy_kwh
        + constants["electricity_price"] * config.dt_h * scour_power
    )
    water_cost = constants["backwash_water_price"] * backwash_water
    shortfall = constants["water_value"] * jnp.maximum(
        metrics.demand * config.dt_h - metrics.permeate_volume_m3, 0.0
    )
    tmp_violation = jnp.maximum(metrics.tmp - constants["tmp_target"], 0.0)
    tmp_penalty = config.reward_w_tmp * reference_value * jnp.square(
        tmp_violation / (constants["tmp_max"] - constants["tmp_target"])
    )
    return -(shortfall + operating_cost + water_cost + cip_cost + tmp_penalty) / reference_value


def _step_info(metrics: MembraneMetrics, done: jax.Array) -> dict[str, jax.Array]:
    return {
        "tmp": metrics.tmp,
        "tmp_sensed": metrics.sensed_tmp,
        "permeate_flow": metrics.permeate_flow,
        "permeate_volume_m3": metrics.permeate_volume_m3,
        "pumping_energy_kwh": metrics.pumping_energy_kwh,
        "feed_tss": metrics.feed_tss,
        "permeate_tss": metrics.permeate_tss,
        "demand": metrics.demand,
        "backwash_age": metrics.backwash_age,
        "cip_remaining": metrics.cip_remaining,
        "flux": metrics.flux,
        "air_scour": metrics.air_scour,
        "done": done,
    }
