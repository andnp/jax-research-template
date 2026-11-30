"""Activation-energy temperature correction, following Arrhenius (1889), Z. Phys. Chem. 4:226."""

import jax
import jax.numpy as jnp


def arrhenius(
    value: jax.Array | float,
    activation_temperature_k: jax.Array | float,
    temperature_k: jax.Array | float,
    reference_temperature_k: jax.Array | float,
):
    return value * jnp.exp(activation_temperature_k * (1.0 / reference_temperature_k - 1.0 / temperature_k))
