"""Monod substrate saturation, following Monod (1949), Annu. Rev. Microbiol. 3:371."""

import jax

from process_control.citations import Citation


def monod(substrate: jax.Array | float, half_saturation: jax.Array | float):
    return substrate / (half_saturation + substrate)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('J. Monod',),
        year=1949,
        title='The Growth of Bacterial Cultures',
        venue='Annual Review of Microbiology 3, 371–394',
        doi='10.1146/annurev.mi.03.100149.002103',
    ),
)
