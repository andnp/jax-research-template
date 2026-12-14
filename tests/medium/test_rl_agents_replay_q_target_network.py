"""A replay Q agent's target network is the online network exactly when its config says so."""

from typing import cast

import jax
import jax.numpy as jnp
from rl_agents.dqn import DQNAgent, DQNConfig
from rl_components.env_protocol import EnvSpec
from rl_components.timestep import Timestep

SPEC = EnvSpec(id="toy", observation_shape=(2,), action_shape=(), num_actions=3)
LEARN_STEPS = 6

EXACT_CONFIG = dict(
    buffer_size=16, batch_size=4, learning_starts=0, train_frequency=1,
    epsilon_start=0.0, epsilon_end=0.0, total_timesteps=10,
)


def _close(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.allclose(a, b, atol=1e-6)


def _timestep(step: int) -> Timestep[jax.Array]:
    observation = jnp.asarray([0.1 * step, 1.0 - 0.1 * step])
    return Timestep(
        reward=jnp.asarray(float(step % 2)),
        discount=jnp.asarray(0.9),
        bootstrap_observation=observation,
        episode_end=jnp.asarray(False),
        observation=observation,
    )


def _learn_for(config: DQNConfig, steps: int) -> tuple[DQNAgent, jax.Array]:
    agent = DQNAgent(config)
    state = agent.init(jax.random.key(0), SPEC)
    for step in range(steps):
        state = agent.step(state, _timestep(step), jnp.asarray(step, jnp.int32)).state
    return agent, state.algorithm_state.train_state.params


def test_online_target_matches_a_traced_tau_that_keeps_the_synced_target() -> None:
    """With frequency 1 and tau 1.0 the target is the online network, so skipping the copy changes no parameter.

    Passing tau as a jnp value makes the config non-concrete and keeps the synced-target path,
    which is the reference this skip must reproduce.
    """
    fast = DQNConfig(target_network_frequency=1, tau=1.0, **EXACT_CONFIG)
    reference = DQNConfig(target_network_frequency=1, tau=cast("float", jnp.asarray(1.0)), **EXACT_CONFIG)

    _, fast_params = _learn_for(fast, LEARN_STEPS)
    _, reference_params = _learn_for(reference, LEARN_STEPS)
    initial = DQNAgent(fast).init(jax.random.key(0), SPEC).algorithm_state.train_state.params

    assert not jax.tree.all(jax.tree.map(jnp.array_equal, fast_params, initial))
    assert jax.tree.all(jax.tree.map(_close, fast_params, reference_params))


def test_target_lags_the_online_network_between_sync_steps() -> None:
    """With frequency 1000 the target stays at its step-0 sync while the online network learns."""
    config = DQNConfig(target_network_frequency=1000, tau=1.0, **EXACT_CONFIG)
    agent = DQNAgent(config)
    initial = agent.init(jax.random.key(0), SPEC)
    initial_params = initial.algorithm_state.train_state.params

    state = agent.step(initial, _timestep(0), jnp.asarray(0, jnp.int32)).state
    for step in range(1, LEARN_STEPS):
        state = agent.step(state, _timestep(step), jnp.asarray(step, jnp.int32)).state

    target = state.algorithm_state.target_params
    assert target is not None
    online = state.algorithm_state.train_state.params
    assert jax.tree.all(jax.tree.map(_close, target, initial_params))
    assert not jax.tree.all(jax.tree.map(jnp.array_equal, online, target))
