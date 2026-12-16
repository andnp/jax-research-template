"""ASMG1 heterotroph processes P1–P9 follow Guo (2014), Appendix E, pp. 189–190."""

import jax
import jax.numpy as jnp
from process_control.citations import Citation
from process_control.rate_laws.andrews import andrews
from process_control.rate_laws.monod import monod
from process_control.rate_laws.noncompetitive_inhibition import noncompetitive_inhibition
from process_control.temperature.ratkowsky import ratkowsky
from process_control.temperature.theta_correction import theta_correction
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def heterotroph_rates(reads: jax.Array, temperature_c: jax.Array, params: ASMG1Params):
    def component(name: str):
        return reads[..., ASMG1_SCHEMA.index(name)]

    s_o = component("s_o")
    s_s = component("s_s")
    s_no3 = component("s_no3")
    s_no2 = component("s_no2")
    s_no = component("s_no")
    s_n2o = component("s_n2o")
    s_nd = component("s_nd")
    x_s = component("x_s")
    x_h = component("x_h")
    x_nd = component("x_nd")

    mu_h = ratkowsky(temperature_c, params.mu_h_t_min, params.mu_h_t_max, params.mu_h_b, params.mu_h_c)
    k_h = theta_correction(params.k_h, params.theta_kh, temperature_c, params.t_ref)
    k_a = theta_correction(params.k_a, params.theta_ka, temperature_c, params.t_ref)
    b_h = theta_correction(params.b_h, params.theta_bh, temperature_c, params.t_ref)
    hydrolysis_denominator = params.k_x * x_h + x_s
    biomass_factor = x_h / jnp.maximum(hydrolysis_denominator, jnp.finfo(reads.dtype).tiny)
    nox = s_no3 + s_no2
    hydrolysis_environment = monod(s_o, params.k_o_hyd) + params.eta_hyd * noncompetitive_inhibition(
        s_o, params.k_o_hyd
    ) * monod(nox, params.k_nox_hyd)

    p1 = k_h * x_s * biomass_factor * hydrolysis_environment
    p2 = k_h * x_nd * biomass_factor * hydrolysis_environment
    p3 = k_a * s_nd * x_h
    p4 = mu_h * monod(s_o, params.k_oh1) * monod(s_s, params.k_s1) * x_h
    # Guo (2014), App. E, pp. 189–190: cancel singular rho_P4/S_O and correct rho_R4/state-symbol typos.
    p5 = (
        mu_h
        * params.eta_h2
        * monod(s_s, params.k_s2)
        * noncompetitive_inhibition(s_o, params.k_oh2)
        * monod(s_no3, params.k_no3)
        * x_h
    )
    p6 = (
        mu_h
        * params.eta_h3
        * monod(s_s, params.k_s3)
        * noncompetitive_inhibition(s_o, params.k_oh3)
        * monod(s_no2, params.k_no2)
        * noncompetitive_inhibition(s_no, params.k_i3_no_h)
        * x_h
    )
    p7 = (
        mu_h
        * params.eta_h4
        * monod(s_s, params.k_s4)
        * noncompetitive_inhibition(s_o, params.k_oh4)
        * andrews(s_no, params.k_no, params.k_i4_no_h)
        * x_h
    )
    p8 = (
        mu_h
        * params.eta_h5
        # Guo (2014), App. E, p. 190: P8 uses K_S1/K_S5 on S_S, not the copied ASMG2d K_F terms.
        * monod(s_s, params.k_s5)
        * noncompetitive_inhibition(s_o, params.k_oh5)
        * monod(s_n2o, params.k_n2o)
        * noncompetitive_inhibition(s_no, params.k_i5_no)
        * x_h
    )
    p9 = b_h * x_h
    return jnp.stack((p1, p2, p3, p4, p5, p6, p7, p8, p9), axis=-1)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering 37(2), 151–163',
        doi='10.1007/s00449-013-0978-3',
        note='Heterotroph kinetics, Appendix D',
    ),
)
