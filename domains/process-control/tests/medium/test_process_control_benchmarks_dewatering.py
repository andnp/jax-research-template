import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.environment import make_dewatering_environment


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
