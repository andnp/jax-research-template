"""ASMG1 process coefficients follow Guo (2014), Appendix D, pp. 185–187."""

import jax.numpy as jnp
from process_control.citations import Citation
from process_control.units.asmg1.parameters import ASMG1Params


def asmg1_stoichiometry(params: ASMG1Params):
    y_h = params.y_h
    eta_yh = params.eta_yh
    y_aob = params.y_aob
    eta_yaob = params.eta_y_aob
    anoxic_factor = (1.0 - y_h * eta_yh) / (y_h * eta_yh)
    denit_factor = 1.0 / (y_aob * eta_yaob)
    p6_alk = -params.i_n_bm / 14.0 + anoxic_factor / 8.0

    # Guo (2014), App. D, p. 186: the printed 7/64 alkalinity term is 1/8 for charge closure.
    return jnp.array(
        [
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 1.0 / 14.0, 0, 0, 0, 0, 0, 0, 0],
            [1 - 1 / y_h, -1 / y_h, 0, -params.i_n_bm, 0, 0, 0, 0, 0, 0, -params.i_n_bm / 14, 0, 0, 1, 0, 0, 0, 0],
            [0, -1 / (y_h * eta_yh), 0, -params.i_n_bm, -7.0 / 8.0 * anoxic_factor, 7.0 / 8.0 * anoxic_factor, 0, 0, 0, 0, -params.i_n_bm / 14, 0, 0, 1, 0, 0, 0, 0],
            [0, -1 / (y_h * eta_yh), 0, -params.i_n_bm, 0, -7.0 / 4.0 * anoxic_factor, 7.0 / 4.0 * anoxic_factor, 0, 0, 0, p6_alk, 0, 0, 1, 0, 0, 0, 0],
            [0, -1 / (y_h * eta_yh), 0, -params.i_n_bm, 0, 0, -7.0 / 4.0 * anoxic_factor, 7.0 / 4.0 * anoxic_factor, 0, 0, -params.i_n_bm / 14, 0, 0, 1, 0, 0, 0, 0],
            [0, -1 / (y_h * eta_yh), 0, -params.i_n_bm, 0, 0, 0, -7.0 / 4.0 * anoxic_factor, 7.0 / 4.0 * anoxic_factor, 0, -params.i_n_bm / 14, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 - params.f_p, -1, 0, 0, params.f_p, params.i_n_bm - params.f_p * params.i_n_xp],
            [1 - 24 / (7 * y_aob), 0, 0, -params.i_n_bm - 1 / y_aob, 0, 1 / y_aob, 0, 0, 0, 0, -params.i_n_bm / 14 - 1 / (7 * y_aob), 0, 0, 0, 1, 0, 0, 0],
            [1 - 8 / (7 * params.y_nob), 0, 0, -params.i_n_bm, 1 / params.y_nob, -1 / params.y_nob, 0, 0, 0, 0, -params.i_n_bm / 14, 0, 0, 0, 0, 1, 0, 0],
            [1 - 16 / (7 * y_aob * eta_yaob), 0, 0, -params.i_n_bm - denit_factor, 0, -denit_factor, 2 * denit_factor, 0, 0, 0, -params.i_n_bm / 14, 0, 0, 0, 1, 0, 0, 0],
            [
                1 - 16 / (7 * y_aob * eta_yaob),
                0,
                0,
                -params.i_n_bm - denit_factor,
                0,
                denit_factor,
                -2 * denit_factor,
                2 * denit_factor,
                0,
                0,
                -params.i_n_bm / 14 - denit_factor / 7,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
            ],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 - params.f_p, 0, -1, 0, params.f_p, params.i_n_bm - params.f_p * params.i_n_xp],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 - params.f_p, 0, 0, -1, params.f_p, params.i_n_bm - params.f_p * params.i_n_xp],
        ],
    )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering 37(2), 151–163',
        doi='10.1007/s00449-013-0978-3',
        note='Stoichiometry, Appendix C',
    ),
)
