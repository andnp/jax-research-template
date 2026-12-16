"""ASMG1 AOB-denitrification processes P12–P13 follow Guo (2014), Appendix E, p. 190."""

import jax
import jax.numpy as jnp
from process_control.chemistry.constants.anthonisen_1976 import free_ammonia, free_nitrous_acid
from process_control.citations import Citation
from process_control.kinetics import ZERO_CELSIUS
from process_control.rate_laws.monod import monod
from process_control.rate_laws.normalized_haldane import normalized_haldane
from process_control.temperature.ratkowsky import ratkowsky
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def aob_denitrification_rates(reads: jax.Array, temperature_c: jax.Array, params: ASMG1Params):
    def component(name: str):
        return reads[..., ASMG1_SCHEMA.index(name)]

    s_o = component("s_o")
    s_nh4 = component("s_nh4")
    s_no2 = component("s_no2")
    s_no = component("s_no")
    x_aob = component("x_aob")
    temperature_k = temperature_c + ZERO_CELSIUS
    s_fa = free_ammonia(s_nh4, jnp.asarray(params.ph), temperature_k)
    s_fna = free_nitrous_acid(s_no2, jnp.asarray(params.ph), temperature_k)
    mu_aob = ratkowsky(temperature_c, params.mu_aob_t_min, params.mu_aob_t_max, params.mu_aob_b, params.mu_aob_c)
    oxygen_response = normalized_haldane(s_o, params.k_so_mod_aobden, params.k_io_mod_aobden)
    free_ammonia_saturation = monod(s_fa, params.k_fa_aobden)
    # Guo (2014), Appendix E, p. 190: correct the printed FA denominator S_O to S_FA.
    p12 = (
        mu_aob
        * params.eta_aobden1
        * monod(s_fna, params.k_fna_aobden)
        * free_ammonia_saturation
        * oxygen_response
        * x_aob
    )
    # Guo (2014), Appendix E, p. 190: P13's NO substrate denominator uses S_NO, not S_FNA.
    p13 = (
        mu_aob
        * params.eta_aobden2
        * monod(s_no, params.k_no_aobden)
        * free_ammonia_saturation
        * oxygen_response
        * x_aob
    )
    return jnp.stack((p12, p13), axis=-1)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Guo', 'Vanrolleghem'),
        year=2014,
        title='Calibration and validation of an activated sludge model for greenhouse gases no. 1 (ASMG1): prediction of temperature-dependent N2O emission dynamics',
        venue='Bioprocess and Biosystems Engineering 37(2), 151–163',
        doi='10.1007/s00449-013-0978-3',
        note='AOB denitrification kinetics, Appendix F',
    ),
)
