import jax
import jax.numpy as jnp

from process_control_benchmarks.rollout import interval_key, split_step_keys
from process_control_benchmarks.observations import normalize_observation


def test_split_step_keys_returns_stable_distinct_keys() -> None:
    """Split one step key into reproducible, independent interval and reset keys."""
    first = split_step_keys(jax.random.key(4))
    repeated = split_step_keys(jax.random.key(4))

    assert jnp.array_equal(first[0], repeated[0])
    assert jnp.array_equal(first[1], repeated[1])
    assert not jnp.array_equal(first[0], first[1])


def test_interval_key_folds_in_the_interval_index() -> None:
    """Give adjacent simulated intervals distinct reproducible random streams."""
    root = jax.random.key(4)

    assert jnp.array_equal(interval_key(root, 0), interval_key(root, 0))
    assert not jnp.array_equal(interval_key(root, 0), interval_key(root, 1))


def test_normalize_observation_maps_sensor_bounds_to_feature_bounds() -> None:
    """Map configured sensor limits into feature limits in the declared dtype."""
    result = normalize_observation(
        jnp.asarray((5.0, 75.0)),
        jnp.asarray((0.0, 0.0)),
        jnp.asarray((10.0, 150.0)),
        jnp.asarray((0.0, -1.0)),
        jnp.asarray((1.0, 1.0)),
        jnp.float32,
    )

    assert result.dtype == jnp.float32
    assert jnp.allclose(result, jnp.asarray((0.5, 0.0)))
