import jax
import jax.numpy as jnp
from process_control.scenarios.drift import ou_ar1_step, random_walk_step


def test_random_walk_uses_the_given_key_and_scale_order() -> None:
    """The walk preserves the legacy innovation order and supports an explicit gain."""
    value = jnp.array([0.5, -1.0])
    key = jax.random.key(12)
    scale = 0.3
    gain = 0.1
    expected = value + jax.random.normal(key, value.shape) * scale * gain

    assert jnp.array_equal(random_walk_step(value, key, scale, gain), expected)


def test_ou_transition_uses_exact_ar1_innovation() -> None:
    """The transition applies the supplied persistence and innovation scale directly."""
    value = jnp.array([0.2, -0.4])
    persistence = jnp.array([0.8, 0.95])
    innovation_scale = jnp.sqrt(1.0 - persistence**2)
    key = jax.random.key(3)
    expected = persistence * value + innovation_scale * jax.random.normal(key, value.shape)

    actual = jax.jit(ou_ar1_step)(value, persistence, innovation_scale, key)

    assert jnp.allclose(actual, expected, rtol=1e-7, atol=0.0)
