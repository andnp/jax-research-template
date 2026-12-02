"""Temperature scenarios for BSM1_LT, following Alex et al. (2008), LTH-IEA-7229, Secs. 2.6 and 6."""

import jax
import jax.numpy as jnp


def seasonal_temperature(time: jax.Array, phase: jax.Array, mean: float, amplitude: float, period: float) -> jax.Array:
    """Annual sinusoidal temperature in °C, following the BSM1_LT 364-day year."""
    return mean + amplitude * jnp.sin(2.0 * jnp.pi * (time / period + phase))
