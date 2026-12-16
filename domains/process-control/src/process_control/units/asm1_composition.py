"""Alex et al. (2008), BSM1 report LTH-IEA-7229, effluent quality definitions in section 6."""

import jax.numpy as jnp

from process_control.citations import Citation
from process_control.units.asm1_parameters import ASM1Params


def asm1_composition(params: ASM1Params):
    """Return ASM1 component weights for COD, TKN, total N, TSS, BOD5, NH4-N and NOx-N."""
    return jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
            [1.0, params.i_xp, params.i_xp, 0.75, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.75, 0.25, 0.0, 0.0],
            [1.0, params.i_xb, params.i_xb, 0.75, 0.25 * (1.0 - params.f_p), 0.0, 0.0],
            [1.0, params.i_xb, params.i_xb, 0.75, 0.25 * (1.0 - params.f_p), 0.0, 0.0],
            [1.0, params.i_xp, params.i_xp, 0.75, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Henze', 'C. P. L. Grady Jr.', 'W. Gujer', 'G. V. R. Marais', 'T. Matsuo'),
        year=1987,
        title='A general model for single-sludge wastewater treatment systems',
        venue='Water Research 21(5), 505–515',
        doi='10.1016/0043-1354(87)90058-3',
    ),
)
