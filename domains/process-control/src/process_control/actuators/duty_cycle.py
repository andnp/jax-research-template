"""Periodic on/off control for actuators with a commanded active fraction."""

import jax
import jax.numpy as jnp


def is_on(time: jax.Array, fraction: float | jax.Array, cycle: float | jax.Array) -> jax.Array:
    """Return whether a periodic actuator is on at `time` for the requested cycle fraction."""
    return jnp.mod(time, cycle) < jnp.clip(fraction, 0.0, 1.0) * cycle
