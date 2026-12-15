"""Flow-weighted rolling averages stored in a fixed-size JAX ring buffer."""

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class RollingAverageState:
    values: jax.Array
    weights: jax.Array
    index: jax.Array


def reset(window_steps: int, dtype: jax.typing.DTypeLike = jnp.float64) -> RollingAverageState:
    if window_steps < 1:
        raise ValueError("rolling-average window must contain at least one sample")
    return RollingAverageState(values=jnp.zeros((window_steps,), dtype=dtype), weights=jnp.zeros((window_steps,), dtype=dtype), index=jnp.zeros((), dtype=jnp.int32))


def advance(state: RollingAverageState, value: jax.Array, weight: jax.Array) -> RollingAverageState:
    return RollingAverageState(
        values=state.values.at[state.index].set(value),
        weights=state.weights.at[state.index].set(weight),
        index=(state.index + 1) % state.values.shape[0],
    )


def mean(state: RollingAverageState) -> jax.Array:
    total_weight = jnp.sum(state.weights)
    return jnp.sum(state.values * state.weights) / jnp.maximum(total_weight, jnp.finfo(state.values.dtype).tiny)
