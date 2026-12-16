"""Andrews substrate inhibition, following Andrews (1968), Biotechnol. Bioeng. 10(6):707."""

import jax

from process_control.citations import Citation


def andrews(substrate: jax.Array | float, half_saturation: jax.Array | float, inhibition_constant: jax.Array | float):
    return substrate / (half_saturation + substrate + substrate**2 / inhibition_constant)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('J. F. Andrews',),
        year=1968,
        title='A Mathematical Model for the Continuous Culture of Microorganisms Utilizing Inhibitory Substrates',
        venue='Biotechnology and Bioengineering 10(6), 707–723',
        doi='10.1002/bit.260100602',
    ),
)
