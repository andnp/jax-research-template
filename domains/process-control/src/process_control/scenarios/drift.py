"""Random-walk and exact OU updates; Uhlenbeck & Ornstein (1930), Phys. Rev. 36:823; Gillespie (1996), Phys. Rev. E 54:2084."""

import jax


def random_walk_step(
    value: jax.Array,
    key: jax.Array,
    scale: float | jax.Array,
    multiplier: float | jax.Array = 1.0,
):
    return value + jax.random.normal(key, value.shape) * scale * multiplier


def ou_ar1_step(value: jax.Array, persistence: jax.Array, innovation_scale: jax.Array, key: jax.Array):
    noise = jax.random.normal(key, value.shape)
    return persistence * value + innovation_scale * noise
