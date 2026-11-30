"""Normalized Haldane oxygen kinetics, following Guo & Vanrolleghem (2014), Bioprocess Biosyst. Eng., Eqs. (1)–(4)."""

import jax
import jax.numpy as jnp


def normalized_haldane(substrate: jax.Array | float, half_saturation: jax.Array | float, inhibition_constant: jax.Array | float):
    eta = 1.0 - 2.0 * jnp.sqrt(half_saturation / inhibition_constant)
    return substrate / (half_saturation + eta * substrate + substrate**2 / inhibition_constant)


def normalized_haldane_parameters(s1: jax.Array | float, s2: jax.Array | float):
    """Compute K_S and K_I from the two half-saturation points using Eqs. (3)–(4)."""
    inhibition_constant = (jnp.sqrt(s1) - jnp.sqrt(s2)) ** 2
    half_saturation = s1 * s2 / inhibition_constant
    return half_saturation, inhibition_constant
