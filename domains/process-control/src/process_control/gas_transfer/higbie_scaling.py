"""Higbie (1935), Trans. AIChE 31:365, as applied in Foley et al. (2010), Water Res. 44:831, Eq. 10."""

import jax
import jax.numpy as jnp
from process_control.citations import Citation


def scaled_kla(reference_kla: jax.Array, diffusivity: jax.Array, reference_diffusivity: jax.Array):
    """Scale kLa by the square root of the diffusivity ratio.

    Higbie 1935, Trans. AIChE 31:365, as applied to gas transfer in Foley et al. 2010 eq. 10.
    """
    return reference_kla * jnp.sqrt(diffusivity / reference_diffusivity)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Higbie',),
        year=1935,
        title='The Rate of Absorption of a Pure Gas into a Still Liquid during Short Periods of Exposure',
        venue='Transactions of the AIChE',
        note='Penetration-theory scaling.',
    ),
    Citation(
        authors=('J. Foley', 'A. de Haas', 'R. Yuan', 'P. Lant'),
        year=2010,
        title='Nitrous oxide generation in full-scale biological nutrient removal wastewater treatment plants',
        venue='Water Research',
        doi='10.1016/j.watres.2009.10.033',
        note='Application of the Higbie scaling and Eq. 10 cited by this module.',
    ),
)
