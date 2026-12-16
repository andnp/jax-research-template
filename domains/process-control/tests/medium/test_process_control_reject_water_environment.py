import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.reject_water.config import RejectWaterConfig
from process_control_benchmarks.reject_water.environment import RejectWaterScenarioState, make_reject_water_environment

type RejectWaterState = EnvState[Handle, RejectWaterScenarioState]


def test_reject_water_matches_the_noise_free_legacy_trace() -> None:
    """Match flows, tank volume, analyzer sampling and timing; the bound plant moves NH4, and the reward on it, by under 0.01."""
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/reject_water_legacy_noise_free.json").read_text())
    columns = {name: index for index, name in enumerate(fixture["columns"])}
    trace = jnp.asarray(fixture["trace"])
    config = RejectWaterConfig(nh4_noise_std=0.0, drift_scale=0.0)
    environment = make_reject_water_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(fixture["seed"]), params)

    def advance(current: RejectWaterState, values: tuple[jax.Array, jax.Array]):
        index, fraction = values
        observation, next_state, reward, done, info = environment.step(
            jax.random.fold_in(jax.random.PRNGKey(fixture["step_key_seed"]), index), current, fraction[None], params
        )
        return next_state, (observation, reward, done, info)

    actions = jnp.asarray(fixture["actions_reject_fraction"])

    def rollout(initial: RejectWaterState):
        return jax.lax.scan(advance, initial, (jnp.arange(fixture["steps"]), actions))

    _, (observation, reward, done, info) = jax.jit(rollout)(state)

    def gap(actual: jax.Array, column: str, scale: float = 1.0) -> float:
        return float(jnp.max(jnp.abs(actual - trace[:, columns[column]] * scale)))

    assert gap(info["reject_flow"], "q_reject") == 0.0
    assert jnp.allclose(info["main_flow"], trace[:, columns["q_main"]], rtol=1e-6, atol=0.0)
    assert gap(observation[:, 2], "obs_time_of_day") == 0.0
    assert gap(observation[:, 5], "obs_flow_change") < 1e-6
    # The tank balance is linear, so RK4 matches the Euler update exactly; what remains is float32 rounding
    # of up to half a step at the tank's capacity on each of the trace's volume updates.
    assert gap(info["tank_volume"], "tank_volume") < fixture["steps"] * float(np.spacing(np.float32(config.reject_tank_max))) / 2
    assert gap(info["measured_nh4"], "obs_nh4_over_10", 10.0) < 1e-2
    assert gap(reward, "reward") < 1e-2
    assert not bool(jnp.any(done))


def test_reject_water_runs_under_jit_vmap_and_scan() -> None:
    """Batched episodes compile once and keep every observation inside its declared space."""
    environment = make_reject_water_environment()
    params = environment.default_params()
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    _, states = jax.vmap(environment.reset, in_axes=(0, None))(keys, params)

    def advance(current: RejectWaterState, index: jax.Array):
        actions = jnp.full((3, 1), 0.3)
        step_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, index)
        observation, next_state, reward, _, _ = jax.vmap(environment.step, in_axes=(0, 0, 0, None))(step_keys, current, actions, params)
        return next_state, (observation, reward)

    def rollout(initial: RejectWaterState):
        return jax.lax.scan(advance, initial, jnp.arange(50))

    _, (observation, reward) = jax.jit(rollout)(states)

    assert observation.shape == (50, 3, 6)
    assert bool(jnp.all(jnp.isfinite(reward)))
    assert bool(jnp.all(observation >= environment.observation_space.low))
    assert bool(jnp.all(observation <= environment.observation_space.high))


def test_baseline_load_complies_but_a_reject_surge_violates() -> None:
    """Monod nitrification clears the baseline load below the limit, while a sustained full return spikes past it."""
    config = RejectWaterConfig(nh4_noise_std=0.0)
    environment = make_reject_water_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)
    settle, surge = 2000, 300
    fractions = jnp.concatenate((jnp.zeros(settle), jnp.ones(surge)))

    def advance(current: RejectWaterState, values: tuple[jax.Array, jax.Array]):
        index, fraction = values
        _, next_state, _, _, info = environment.step(jax.random.fold_in(jax.random.PRNGKey(1), index), current, fraction[None], params)
        return next_state, info["measured_nh4"]

    def rollout(initial: RejectWaterState):
        return jax.lax.scan(advance, initial, (jnp.arange(settle + surge), fractions))

    _, nh4 = jax.jit(rollout)(state)

    assert float(nh4[settle - 1]) < config.nh4_limit
    assert float(jnp.max(nh4[settle:])) > config.nh4_limit
