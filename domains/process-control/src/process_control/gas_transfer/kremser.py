"""Kremser absorption-factor solution for a counter-current column."""

import jax
import jax.numpy as jnp
from process_control.citations import Citation


def kremser_fraction(ntu: jax.Array, stripping_factor: jax.Array):
    """Share of the inlet's approach to equilibrium a counter-current column achieves, (y_in - y_out)/(y_in - m x_in).

    Kremser in overall gas transfer units with S = m G / L: (1 - u)/(1 - S u) for S < 1 and (1 - u)/(S - u) for
    S > 1, u = exp(-NTU |1 - S|), tending to 1 - exp(-NTU) as the liquid flow grows and NTU/(1 + NTU) at S = 1.
    """
    gap = jnp.abs(1.0 - stripping_factor)
    near_one = gap * ntu < 1e-6
    u = jnp.exp(-ntu * gap)
    inverse_reach = jnp.where(near_one, 1.0 / ntu, gap * jnp.where(stripping_factor > 1.0, u, 1.0) / jnp.where(near_one, 1.0, -jnp.expm1(-ntu * gap)))
    return 1.0 / (inverse_reach + stripping_factor)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Kremser',),
        year=1930,
        title='Theoretical analysis of absorption process',
        venue='National Petroleum News 22(21)',
        note='Counter-current absorber absorption-factor equation.',
    ),
)
