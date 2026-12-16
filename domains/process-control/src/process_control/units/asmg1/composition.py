"""ASMG1 composition follows Guo (2014), Appendix F, p. 191, with BSM1 quality columns."""

import jax.numpy as jnp
from process_control.citations import Citation
from process_control.units.asmg1.parameters import ASMG1Params


def asmg1_composition(params: ASMG1Params):
    return jnp.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, params.i_n_xp, params.i_n_xp, 0.75, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.75, 0.25, 0.0, 0.0],
            [1.0, params.i_n_bm, params.i_n_bm, 0.75, 0.25 * (1.0 - params.f_p), 0.0, 0.0],
            [1.0, params.i_n_bm, params.i_n_bm, 0.75, 0.25 * (1.0 - params.f_p), 0.0, 0.0],
            [1.0, params.i_n_bm, params.i_n_bm, 0.75, 0.25 * (1.0 - params.f_p), 0.0, 0.0],
            [1.0, params.i_n_xp, params.i_n_xp, 0.75, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )


def asmg1_conservation_composition(params: ASMG1Params):
    # Guo (2014), Appendix F, p. 191 prints positive oxidized-N COD weights and +31/14 for N2O; audited values are negative, with N2O -32/14, to close COD.
    return jnp.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0 / 14.0],
            [-64.0 / 14.0, 1.0, -1.0 / 14.0],
            [-48.0 / 14.0, 1.0, -1.0 / 14.0],
            [-40.0 / 14.0, 1.0, 0.0],
            [-32.0 / 14.0, 1.0, 0.0],
            [-24.0 / 14.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, params.i_n_xp, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, params.i_n_bm, 0.0],
            [1.0, params.i_n_bm, 0.0],
            [1.0, params.i_n_bm, 0.0],
            [1.0, params.i_n_xp, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering',
        doi='10.1007/s00449-013-0978-3',
        note='Appendix F p. 191 composition matrix. The conservation matrix signs are audited locally to close COD; they intentionally correct the printed oxidized-N weights.',
    ),
)
