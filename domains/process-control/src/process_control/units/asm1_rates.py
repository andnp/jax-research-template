from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.binding import NamedAccess
from process_control.citations import Citation
from process_control.kinetics import ZERO_CELSIUS
from process_control.rate_laws.monod import monod
from process_control.rate_laws.noncompetitive_inhibition import noncompetitive_inhibition
from process_control.units.asm1 import ASM1_ACCESS
from process_control.units.asm1_parameters import ASM1Params, ThetaCoeffs, apply_theta_correction


def asm1_reaction_rates(reads: jax.Array, params: ASM1Params):
    """ASM1 biological reaction rates per hour of the `ASM1_ACCESS` writes, from its reads along the last axis."""
    s_s, x_s, x_bh, x_ba, s_o, s_no, s_nh, s_nd, x_nd = jnp.unstack(reads, axis=-1)

    rho_1 = params.mu_h * monod(s_s, params.k_s) * monod(s_o, params.k_o_h) * x_bh
    rho_2 = (
        params.mu_h
        * monod(s_s, params.k_s)
        * noncompetitive_inhibition(s_o, params.k_o_h)
        * monod(s_no, params.k_no)
        * params.eta_g
        * x_bh
    )
    rho_3 = params.mu_a * monod(s_nh, params.k_nh) * monod(s_o, params.k_o_a) * x_ba
    rho_4 = params.b_h * x_bh
    rho_5 = params.b_a * x_ba
    rho_6 = params.k_a * s_nd * x_bh
    x_ratio = x_s / (x_bh + 1e-10)
    rho_7 = (
        params.k_h
        * monod(x_ratio, params.k_x)
        * (
            monod(s_o, params.k_o_h)
            + params.eta_h
            * noncompetitive_inhibition(s_o, params.k_o_h)
            * monod(s_no, params.k_no)
        )
        * x_bh
    )
    rho_8 = rho_7 * (x_nd / (x_s + 1e-10))

    alk_anox = (1.0 - params.y_h) / (14.0 * 2.86 * params.y_h) - params.i_xb / 14.0
    alk_aer = params.i_xb / 14.0 + 1.0 / (7.0 * params.y_a)
    return jnp.stack(
        [
            -rho_1 / params.y_h - rho_2 / params.y_h + rho_7,
            (1.0 - params.f_p) * rho_4 + (1.0 - params.f_p) * rho_5 - rho_7,
            rho_1 + rho_2 - rho_4,
            rho_3 - rho_5,
            params.f_p * rho_4 + params.f_p * rho_5,
            -(1.0 - params.y_h) / params.y_h * rho_1 - (4.57 - params.y_a) / params.y_a * rho_3,
            -(1.0 - params.y_h) / (2.86 * params.y_h) * rho_2 + rho_3 / params.y_a,
            -params.i_xb * rho_1 - params.i_xb * rho_2 - (params.i_xb + 1.0 / params.y_a) * rho_3 + rho_6,
            -rho_6 + rho_8,
            (params.i_xb - params.f_p * params.i_xp) * rho_4 + (params.i_xb - params.f_p * params.i_xp) * rho_5 - rho_8,
            -params.i_xb / 14.0 * rho_1 + alk_anox * rho_2 - alk_aer * rho_3 + rho_6 / 14.0,
        ],
        axis=-1,
    )


@dataclass(frozen=True)
class ASM1Kinetics:
    """ASM1 kinetics with rate constants θ-corrected from their `t_ref` (°C) values on every call."""

    theta: ThetaCoeffs = ThetaCoeffs()

    @property
    def access(self) -> NamedAccess:
        return ASM1_ACCESS

    def rates(self, reads: jax.Array, temperature_k: jax.Array, params: ASM1Params) -> jax.Array:
        return asm1_reaction_rates(reads, apply_theta_correction(params, temperature_k - ZERO_CELSIUS, self.theta))

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Henze', 'C. P. L. Grady Jr.', 'W. Gujer', 'G. V. R. Marais', 'T. Matsuo'),
        year=1987,
        title='A general model for single-sludge wastewater treatment systems',
        venue='Water Research 21(5), 505–515',
        doi='10.1016/0043-1354(87)90058-3',
    ),
)
