import jax


def split_step_keys(key: jax.Array) -> tuple[jax.Array, jax.Array]:
    first, second = jax.random.split(key)
    return first, second


def interval_key(root: jax.Array, index: jax.Array) -> jax.Array:
    return jax.random.fold_in(root, index)
