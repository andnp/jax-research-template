"""Stateless selection for a two-threshold hysteresis state."""

import math

import jax
import jax.numpy as jnp


def hysteresis_state(
    previous: jax.Array,
    measurement: jax.Array,
    low_threshold: float,
    high_threshold: float,
    *,
    low_state: bool = False,
    high_state: bool = True,
) -> jax.Array:
    """Select the low or high state at its threshold and retain the state between them."""
    if not math.isfinite(low_threshold) or not math.isfinite(high_threshold) or low_threshold >= high_threshold:
        raise ValueError("hysteresis thresholds must be finite and increasing")
    if low_state == high_state:
        raise ValueError("hysteresis boundary states must differ")
    return jnp.where(
        measurement <= low_threshold,
        low_state,
        jnp.where(measurement >= high_threshold, high_state, previous),
    )
