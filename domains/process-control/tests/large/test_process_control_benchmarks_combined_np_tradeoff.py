"""Ten-day, multi-seed qualification of Combined N+P policy trade-offs."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from process_control_benchmarks.combined_np.environment import make_combined_np_environment

_SEEDS = jnp.arange(6)
_DAYS = 10
_AVERAGED_DAYS = 3
_BEST_CONSTANT = jnp.asarray((0.65, 1.0, 0.9, 0.25))


def _mean_rewards(policy: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """Average per-step reward over the final three days of each ten-day rollout."""
    environment = make_combined_np_environment()
    params = environment.default_params()
    n_steps = _DAYS * environment.config.steps_per_day

    def rollout(seed: jax.Array) -> jax.Array:
        observation, state = environment.reset(jax.random.PRNGKey(seed), params)

        def body(carry: tuple, key: jax.Array):
            state, observation = carry
            observation, state, reward, _done, _info = environment.step(key, state, policy(observation), params)
            return (state, observation), reward

        keys = jax.random.split(jax.random.PRNGKey(seed + 100), n_steps)
        _, rewards = jax.lax.scan(body, (state, observation), keys)
        return rewards[-_AVERAGED_DAYS * environment.config.steps_per_day :].mean()

    return jax.jit(jax.vmap(rollout))(_SEEDS)


def _constant(action: jax.Array) -> Callable[[jax.Array], jax.Array]:
    return lambda _observation: action


def _feedback(observation: jax.Array) -> jax.Array:
    """Use measured effluent nutrients to move aeration, Fe, and carbon around the tuned operating point."""
    po4, nh4, no3 = observation[0], observation[1], observation[2]
    aeration = 0.65 + 0.16 * (nh4 - 3.0 / 35.0)
    iron = 0.9 + 1.6 * (po4 - 0.8 / 10.0)
    carbon = 0.25 + 0.025 * (no3 - 6.5 / 20.0)
    return jnp.clip(jnp.array((aeration, 1.0, iron, carbon)), 0.0, 1.0)


class TestCombinedNPTradeoff:
    def test_tuned_constant_beats_zero_mid_and_max_actions(self) -> None:
        """The tuned interior action outperforms endpoint and midpoint controls.

        Average each policy over the final three days of a ten-day rollout.
        """
        best = float(_mean_rewards(_constant(_BEST_CONSTANT)).mean())

        for action in (jnp.zeros(4), jnp.full(4, 0.5), jnp.ones(4)):
            assert best > float(_mean_rewards(_constant(action)).mean()) + 0.05

    def test_feedback_beats_the_tuned_constant_on_shared_seeds(self) -> None:
        """Measured nutrient feedback improves the compliance-cost trade-off.

        Every seed must beat the tuned constant policy by the required margin.
        """
        constant = _mean_rewards(_constant(_BEST_CONSTANT))
        feedback = _mean_rewards(_feedback)

        assert bool(jnp.all(feedback > constant))
        assert float((feedback - constant).mean()) > 0.03
