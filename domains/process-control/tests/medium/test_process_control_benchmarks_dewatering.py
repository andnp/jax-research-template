import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.environment import (
    DewateringEnvironmentScenario,
    make_dewatering_environment,
)
from process_control_benchmarks.environment import EnvState


def test_dewatering_environment_step_returns_process_metrics() -> None:
    """A bounded controller action advances the press and returns finite reward metrics."""
    config = DewateringConfig(filtrate_noise_std=0.0, dryness_noise_std=0.0)
    environment = make_dewatering_environment(config)
    params = environment.default_params()
    observation, state = environment.reset(jax.random.PRNGKey(0), params)

    next_observation, _, reward, done, info = environment.step(
        jax.random.PRNGKey(1), state, jnp.asarray([0.6, 0.55]), params
    )

    assert observation.shape == (6,)
    assert next_observation.shape == (6,)
    assert jnp.isfinite(reward)
    assert not done
    assert info["integration_status"] == AdvanceStatus.SUCCESS
    assert info["throughput"] > 0.0
    assert info["filtrate_ideal"] >= 0.0


def test_moderate_dewatering_policy_reduces_overflow_cost_against_idle() -> None:
    """A moderate press policy keeps the tank below capacity and outperforms an idle belt."""
    config = DewateringConfig(
        feed_tss_drift_scale=0.0,
        q_in_drift_scale=0.0,
        polymer_demand_drift_scale=0.0,
        filtrate_noise_std=0.0,
        dryness_noise_std=0.0,
    )
    environment = make_dewatering_environment(config)
    params = environment.default_params()
    initial_observation, initial_state = environment.reset(jax.random.PRNGKey(2), params)
    keys = jax.random.split(jax.random.PRNGKey(3), 80)

    def average_reward(action: jax.Array) -> jax.Array:
        def step(
            carry: tuple[jax.Array, EnvState[Handle, DewateringEnvironmentScenario]],
            key: jax.Array,
        ) -> tuple[tuple[jax.Array, EnvState[Handle, DewateringEnvironmentScenario]], jax.Array]:
            observation, state = carry
            observation, state, reward, _, _ = environment.step(key, state, action, params)
            return (observation, state), reward

        _, rewards = jax.lax.scan(step, (initial_observation, initial_state), keys)
        return jnp.mean(rewards)

    compiled_rollout = jax.jit(average_reward)
    moderate = compiled_rollout(jnp.asarray([0.6, 0.55]))
    idle = compiled_rollout(jnp.asarray([0.0, 0.0]))

    assert moderate > idle
