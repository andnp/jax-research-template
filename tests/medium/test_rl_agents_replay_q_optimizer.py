"""A replay Q agent learns with whichever optimizer it is built with."""

import jax
import jax.numpy as jnp
import optax
from rl_agents.dqn import DQNConfig, dqn_loss
from rl_agents.replay_q_agent import ReplayQAgent
from rl_components.env_protocol import EnvSpec
from rl_components.timestep import Timestep
from rl_networks.q_networks import make_q_network

_SPEC = EnvSpec(id="toy", observation_shape=(2,), action_shape=(), num_actions=3)


def _timestep(reward: float, discount: float, observation: jax.Array) -> Timestep[jax.Array]:
    return Timestep(
        reward=jnp.asarray(reward, jnp.float32),
        discount=jnp.asarray(discount, jnp.float32),
        bootstrap_observation=observation,
        episode_end=jnp.asarray(False),
        observation=observation,
    )


def test_sgd_moves_parameters_by_the_learning_rate_times_the_loss_gradient() -> None:
    """One learning step with SGD is exactly ``params - learning_rate * grad`` on the stored transition.

    A one-transition buffer makes the sampled minibatch the transition just closed, so the
    expected update is computable from the real loss without replaying the sampler.
    """
    config = DQNConfig(
        learning_rate=0.1, buffer_size=1, batch_size=1, learning_starts=0, train_frequency=1,
        epsilon_start=0.0, epsilon_end=0.0, total_timesteps=10,
    )
    agent = ReplayQAgent(
        config,
        lambda num_actions, shape: make_q_network(config, num_actions, observation_shape=shape),
        dqn_loss,
        optimizer=optax.sgd,
    )
    first, second = jnp.asarray([0.1, -0.2]), jnp.asarray([0.3, 0.4])

    opened = agent.step(agent.init(jax.random.key(0), _SPEC), _timestep(0.0, 0.0, first), jnp.asarray(0, jnp.int32))
    before = opened.state.algorithm_state
    closed = agent.step(opened.state, _timestep(1.0, 0.9, second), jnp.asarray(1, jnp.int32))
    assert before.target_params is not None

    gradient = jax.grad(dqn_loss)(
        before.train_state.params,
        before.target_params,
        first[None],
        opened.action[None],
        jnp.asarray([1.0]),
        second[None],
        jnp.asarray([0.9]),
        apply_fn=before.train_state.apply_fn,
    )

    def sgd_step(param: jax.Array, grad: jax.Array) -> jax.Array:
        return param - 0.1 * grad

    def close(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.allclose(a, b, atol=1e-6)

    expected = jax.tree.map(sgd_step, before.train_state.params, gradient)
    learned = closed.state.algorithm_state.train_state.params
    assert jax.tree.all(jax.tree.map(close, learned, expected))
    assert not jax.tree.all(jax.tree.map(jnp.array_equal, learned, before.train_state.params))
