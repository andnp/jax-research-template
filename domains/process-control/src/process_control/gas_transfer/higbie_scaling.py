"""Higbie (1935), Trans. AIChE 31:365, as applied in Foley et al. (2010), Water Res. 44:831, Eq. 10."""

import jax
import jax.numpy as jnp


def scaled_kla(reference_kla: jax.Array, diffusivity: jax.Array, reference_diffusivity: jax.Array):
    """Scale kLa by the square root of the diffusivity ratio.

    Higbie 1935, Trans. AIChE 31:365, as applied to gas transfer in Foley et al. 2010 eq. 10.
    """
    return reference_kla * jnp.sqrt(diffusivity / reference_diffusivity)
