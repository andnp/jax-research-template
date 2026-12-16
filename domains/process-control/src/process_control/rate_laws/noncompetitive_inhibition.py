"""K/(K + I) switching function, following Henze et al. (1987), IAWPRC STR 1."""

import jax

from process_control.citations import Citation


def noncompetitive_inhibition(inhibitor: jax.Array | float, constant: jax.Array | float):
    return constant / (constant + inhibitor)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Henze', 'Grady', 'Gujer', 'Marais', 'Matsuo'),
        year=1987,
        title='Activated sludge model No. 1',
        venue='IAWPRC Scientific and Technical Report No. 1',
    ),
)
