"""Thirty-minute supervisory environment for the identified H2S scrubber."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.integration_records import AdvanceStatus
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.episode import auto_reset, status_info
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.model import build_h2s_scrubber_model
from process_control_benchmarks.h2s_scrubber.scenario import (
    H2SScrubberScenarioState,
    advance_scenario,
    initial_exogenous,
    initial_scenario_state,
)
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import IntervalCarry, IntervalProposal, interval_key, scan_intervals, split_step_keys
from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class H2SEconomicTotals:
    caustic_l: jax.Array
    bleach_l: jax.Array
    makeup_l: jax.Array
    energy_kwh: jax.Array


@jax_dataclass
class H2SEnvironmentScenario:
    scenario: H2SScrubberScenarioState
    status: StepStatus
    observation: jax.Array
    totals: H2SEconomicTotals


@dataclass(frozen=True, eq=False)
class H2SScrubberEnvironment:
    config: H2SScrubberConfig
    model: BoundModel
    observation_space: BoundedArraySpace
    action_space: BoundedArraySpace

    def default_params(self) -> EnvParams[Params, None]:
        return EnvParams(self.model.default_params(), None, {})

    def reset(self, key: jax.Array, params: EnvParams[Params, None]) -> tuple[jax.Array, EnvState[Handle, H2SEnvironmentScenario]]:
        scenario_key, model_key = split_step_keys(key)
        scenario = initial_scenario_state(scenario_key)
        handle, sensors, status = self.model.init(model_key, params.model_params, initial_exogenous(self.config))
        observation = _observation(sensors, self.observation_space.dtype)
        next_scenario = H2SEnvironmentScenario(scenario, status, observation, _totals(sensors))
        return observation, EnvState(handle, next_scenario, jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def step(
        self,
        key: jax.Array,
        state: EnvState[Handle, H2SEnvironmentScenario],
        action: jax.Array,
        params: EnvParams[Params, None],
    ) -> tuple[jax.Array, EnvState[Handle, H2SEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]]:
        if action.shape != (3,):
            raise ValueError(f"H2S action must have shape (3,), got {action.shape}")
        action = jnp.clip(action, 0.0, 1.0).astype(self.observation_space.dtype)
        interval_root, reset_key = split_step_keys(key)
        interval_steps = round(self.config.supervisory_period_hours / self.config.dt)
        prior = state.scenario_state
        carry = IntervalCarry(
            state.handle,
            prior,
            jnp.asarray(0.0, self.observation_space.dtype),
            (prior.status.integration_status == AdvanceStatus.SUCCESS) & ~prior.status.held_last_good,
            prior.status,
            prior.observation,
            prior.totals,
        )

        def transition(
            current: IntervalCarry[Handle, H2SEnvironmentScenario, H2SEconomicTotals], index: jax.Array
        ) -> IntervalProposal[Handle, H2SEnvironmentScenario, H2SEconomicTotals]:
            rng = interval_key(interval_root, index)
            scenario, exogenous = advance_scenario(self.config, current.scenario_state.scenario, interval_key(rng, 1))
            observation = _observation(current.handle._state.sensors, self.observation_space.dtype)
            setpoints = {
                "ph_setpoint": self.config.caustic.setpoint.low + action[0] * (self.config.caustic.setpoint.high - self.config.caustic.setpoint.low),
                "orp_setpoint": self.config.bleach.setpoint.low + action[1] * (self.config.bleach.setpoint.high - self.config.bleach.setpoint.low),
                "makeup_setpoint": self.config.makeup.setpoint.low + action[2] * (self.config.makeup.setpoint.high - self.config.makeup.setpoint.low),
            }
            handle, sensors, status = self.model.step(current.handle, setpoints, exogenous, interval_key(rng, 2), params.model_params)
            totals = _totals(sensors)
            reward = _reward(sensors, self.config)
            next_state = H2SEnvironmentScenario(scenario, status, observation, totals)
            return IntervalProposal(handle, next_state, observation, reward, status, totals)

        final = scan_intervals(carry, jnp.arange(interval_steps, dtype=jnp.int32), transition)
        horizon = state.episode_step + 1 >= self.config.steps_per_day / interval_steps
        done = ~final.active | horizon
        next_state = EnvState(final.handle, final.scenario_state, state.time_index + interval_steps, state.episode_step + 1)
        info = status_info(final.status, horizon) | {"terminal_observation": final.observation}
        reset_observation, reset_state = self.reset(reset_key, params)
        observation, next_state = auto_reset(done, final.observation, next_state, reset_observation, reset_state)
        return observation, next_state, final.reward_sum, done, info


def make_h2s_scrubber_environment(config: H2SScrubberConfig | None = None) -> H2SScrubberEnvironment:
    selected = H2SScrubberConfig() if config is None else config
    return H2SScrubberEnvironment(
        selected,
        build_h2s_scrubber_model(selected),
        BoundedArraySpace((12,), (0.0,) * 12, (1.0,) * 12),
        BoundedArraySpace((3,), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    )


def _totals(sensors: Mapping[str, jax.Array]) -> H2SEconomicTotals:
    return H2SEconomicTotals(
        sensors["caustic_volume_total"],
        sensors["bleach_volume_total"],
        sensors["makeup_volume_total"],
        sensors["energy_total"],
    )


def _observation(sensors: Mapping[str, jax.Array], dtype: jnp.dtype) -> jax.Array:
    values = jnp.stack(tuple(sensors[name] for name in (
        "ph", "orp", "level", "inlet_h2s", "outlet_h2s", "gas_flow", "removal", "caustic_pump",
        "bleach_pump", "makeup_flow", "sump_temperature", "time_fraction",
    )))
    low = jnp.asarray((0.0, -1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -50.0, 0.0))
    high = jnp.asarray((14.0, 1000.0, 0.7, 100000.0, 30.0, 100000.0, 1.0, 125.0, 125.0, 40.0, 100.0, 1.0))
    return normalize_observation(values, low, high, jnp.zeros((12,)), jnp.ones((12,)), dtype)


def _reward(sensors: Mapping[str, jax.Array], config: H2SScrubberConfig) -> jax.Array:
    costs = config.costs
    caustic = sensors["caustic_flow"] * config.dt * costs.caustic_per_l
    bleach = sensors["bleach_flow"] * config.dt * costs.bleach_per_l
    makeup = sensors["makeup_flow"] * 60.0 * config.dt * costs.makeup_per_l
    target = jnp.minimum(
        config.objective.target_efficiency,
        1.0 - config.objective.outlet_h2s_limit_ppm / jnp.maximum(sensors["inlet_h2s"], config.objective.outlet_h2s_limit_ppm),
    )
    penalty = config.objective.efficiency_penalty_weight * jnp.maximum(target - sensors["removal"], 0.0)
    return -(penalty + costs.weight * (caustic + bleach + makeup))
