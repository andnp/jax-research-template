import jax
import jax.numpy as jnp


def normalize_observation(
    values: jax.Array,
    source_low: jax.Array,
    source_high: jax.Array,
    target_low: jax.Array,
    target_high: jax.Array,
    dtype: jax.typing.DTypeLike,
) -> jax.Array:
    width = source_high - source_low
    safe_width = jnp.where(width == 0, 1, width)
    normalized = target_low + (values - source_low) / safe_width * (target_high - target_low)
    return jnp.where(width == 0, target_low, normalized).astype(dtype)
