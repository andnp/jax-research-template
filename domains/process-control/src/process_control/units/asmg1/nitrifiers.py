"""ASMG1 nitrifier processes P10–P11 and P14–P15 follow Guo (2014), Appendix E, pp. 189–190."""

import jax
import jax.numpy as jnp
from process_control.chemistry.constants.anthonisen_1976 import free_ammonia, free_nitrous_acid
from process_control.citations import Citation
from process_control.kinetics import ZERO_CELSIUS
from process_control.rate_laws.andrews import andrews
from process_control.rate_laws.monod import monod
from process_control.rate_laws.noncompetitive_inhibition import noncompetitive_inhibition
from process_control.temperature.ratkowsky import ratkowsky
from process_control.temperature.theta_correction import theta_correction
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def nitrifier_rates(reads: jax.Array, temperature_c: jax.Array, params: ASMG1Params):
    def component(name: str):
        return reads[..., ASMG1_SCHEMA.index(name)]

    s_o = component("s_o")
    s_nh4 = component("s_nh4")
    s_no2 = component("s_no2")
    x_aob = component("x_aob")
    x_nob = component("x_nob")
    temperature_k = temperature_c + ZERO_CELSIUS
    s_fa = free_ammonia(s_nh4, jnp.asarray(params.ph), temperature_k)
    s_fna = free_nitrous_acid(s_no2, jnp.asarray(params.ph), temperature_k)
    mu_aob = ratkowsky(temperature_c, params.mu_aob_t_min, params.mu_aob_t_max, params.mu_aob_b, params.mu_aob_c)
    mu_nob = ratkowsky(temperature_c, params.mu_nob_t_min, params.mu_nob_t_max, params.mu_nob_b, params.mu_nob_c)
    b_aob = theta_correction(params.b_aob, params.theta_baob, temperature_c, params.t_ref)
    b_nob = theta_correction(params.b_nob, params.theta_bnob, temperature_c, params.t_ref)

    p10 = (
        mu_aob
        * andrews(s_fa, params.k_fa, params.k_ifa1)
        * noncompetitive_inhibition(s_fna, params.k_ifna1)
        * monod(s_o, params.k_oa1)
        * x_aob
    )
    # Hiatt & Grady (2008) R10 names K_I10,FNA and K_I10,FA; Guo & Vanrolleghem (2014), Table 3, calibrates them.
    p11 = (
        mu_nob
        * andrews(s_fna, params.k_fna, params.k_i10_fna)
        * noncompetitive_inhibition(s_fa, params.k_i10_fa)
        * monod(s_o, params.k_oa2)
        * x_nob
    )
    p14 = b_aob * x_aob
    p15 = b_nob * x_nob
    return jnp.stack((p10, p11, p14, p15), axis=-1)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering 37(2), 151–163',
        doi='10.1007/s00449-013-0978-3',
        note='Nitrifier kinetics, Appendix E',
    ),
)
