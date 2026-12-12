from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, init=False)
class BoundedArraySpace:
    shape: tuple[int, ...]
    low: jax.Array
    high: jax.Array

    def __init__(
        self,
        shape: tuple[int, ...],
        low: jax.Array | float | tuple[float, ...],
        high: jax.Array | float | tuple[float, ...],
    ) -> None:
        low_array = np.broadcast_to(np.asarray(low, dtype=np.float32), shape)
        high_array = np.broadcast_to(np.asarray(high, dtype=np.float32), shape)
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("space dimensions must be positive")
        if np.any(~np.isfinite(low_array)) or np.any(~np.isfinite(high_array)) or np.any(low_array > high_array):
            raise ValueError("space bounds must be finite and satisfy low <= high")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "low", jnp.asarray(low_array))
        object.__setattr__(self, "high", jnp.asarray(high_array))

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(jnp.float32)

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.uniform(key, self.shape, dtype=jnp.float32, minval=self.low, maxval=self.high)

    def contains(self, value: jax.Array) -> jax.Array:
        if value.shape != self.shape:
            return jnp.asarray(False)
        return jnp.all(jnp.isfinite(value) & (value >= self.low) & (value <= self.high))
