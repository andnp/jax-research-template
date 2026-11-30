"""Monod substrate saturation, following Monod (1949), Annu. Rev. Microbiol. 3:371."""

import jax


def monod(substrate: jax.Array | float, half_saturation: jax.Array | float):
    return substrate / (half_saturation + substrate)
