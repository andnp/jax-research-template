"""Andrews substrate inhibition, following Andrews (1968), Biotechnol. Bioeng. 10(6):707."""

import jax


def andrews(substrate: jax.Array | float, half_saturation: jax.Array | float, inhibition_constant: jax.Array | float):
    return substrate / (half_saturation + substrate + substrate**2 / inhibition_constant)
