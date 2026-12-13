import jax
import jax.numpy as jnp

from process_control_benchmarks.rollout import interval_key, split_step_keys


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
