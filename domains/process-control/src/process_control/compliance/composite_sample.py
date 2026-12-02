"""Non-overlapping flow-weighted composite samples with a temperature assessment gate."""

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class CompositeSampleState:
    weighted_total: jax.Array
    total_weight: jax.Array
    elapsed: jax.Array


@jax_dataclass
class CompositeSampleOutput:
    value: jax.Array
    closed: jax.Array
    assessed: jax.Array


def reset() -> CompositeSampleState:
    return CompositeSampleState(weighted_total=jnp.zeros(()), total_weight=jnp.zeros(()), elapsed=jnp.zeros(()))


def advance(
    state: CompositeSampleState,
    value: jax.Array,
    flow: jax.Array,
    temperature: jax.Array,
    dt: float | jax.Array,
    window_hours: float | jax.Array,
    minimum_temperature: float | jax.Array = 12.0,
) -> tuple[CompositeSampleState, CompositeSampleOutput]:
    sample_weight = jnp.maximum(flow, 0.0) * dt
    weighted_total = state.weighted_total + value * sample_weight
    total_weight = state.total_weight + sample_weight
    elapsed = state.elapsed + dt
    closed = elapsed >= window_hours
    sample = weighted_total / jnp.maximum(total_weight, jnp.finfo(weighted_total.dtype).tiny)
    output = CompositeSampleOutput(
        value=jnp.where(closed, sample, 0.0),
        closed=closed,
        assessed=closed & (temperature >= minimum_temperature),
    )
    next_state = CompositeSampleState(
        weighted_total=jnp.where(closed, 0.0, weighted_total),
        total_weight=jnp.where(closed, 0.0, total_weight),
        elapsed=jnp.where(closed, 0.0, elapsed),
    )
    return next_state, output
