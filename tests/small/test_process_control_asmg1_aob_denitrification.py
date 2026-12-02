import math

import jax.numpy as jnp
from process_control.units.asmg1.aob_denitrification import aob_denitrification_rates
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_aob_denitrification_reproduces_the_modified_source_formulas():
    """
    G&V (2014), Eqs. 1–5 p. 153 and Table 4 p. 157; Guo (2014), App. E p. 190; Anthonisen (1976), Eqs. A2/A4.
    """
    params = ASMG1Params()
    values = dict.fromkeys(ASMG1_SCHEMA.names, 0.0)
    values.update(s_o=0.4, s_nh4=5.0, s_no2=2.0, s_no=0.1, x_aob=100.0)
    state = jnp.array([values[name] for name in ASMG1_SCHEMA.names])

    rates = aob_denitrification_rates(state, jnp.array(15.0), params)

    temperature_k = 288.15
    fa = 5.0 * 10.0**7 / (math.exp(6344.0 / temperature_k) + 10.0**7)
    fna = 2.0 / (1.0 + math.exp(-2300.0 / temperature_k) * 10.0**7)
    mu_aob = (0.0255 * 30.0 * (1.0 - math.exp(0.15 * (15.0 - 50.0)))) ** 2
    eta_haldane = 1.0 - 2.0 * math.sqrt(11.4 / 0.035)
    oxygen = 0.4 / (11.4 + eta_haldane * 0.4 + 0.4**2 / 0.035)
    fa_term = fa / (0.0027 + fa)
    p12 = mu_aob * 0.5 * fna / (0.0006 + fna) * fa_term * oxygen * 100.0
    p13 = mu_aob * 0.5 * 0.1 / (1.0 + 0.1) * fa_term * oxygen * 100.0

    assert jnp.allclose(rates, jnp.array([p12, p13]))
