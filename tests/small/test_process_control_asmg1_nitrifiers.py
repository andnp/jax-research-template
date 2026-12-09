import math
from dataclasses import replace

import jax.numpy as jnp
from process_control.units.asmg1.nitrifiers import nitrifier_rates
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_nitrifier_rates_reproduce_guo_equations():
    """Guo (2014), Appendix E, pp. 189–190, and Table 4.2, pp. 118–122, define these rates.

    FA/FNA use Anthonisen (1976), Eqs. A2/A4.
    """
    params = ASMG1Params()
    values = dict.fromkeys(ASMG1_SCHEMA.names, 0.0)
    values.update(s_o=1.0, s_nh4=5.0, s_no2=2.0, x_aob=100.0, x_nob=50.0)
    state = jnp.array([values[name] for name in ASMG1_SCHEMA.names])

    rates = nitrifier_rates(state, jnp.array(15.0), params)

    temperature_k = 288.15
    fa = 5.0 * 10.0**7 / (math.exp(6344.0 / temperature_k) + 10.0**7)
    fna = 2.0 / (1.0 + math.exp(-2300.0 / temperature_k) * 10.0**7)
    mu_aob = (0.0255 * 30.0 * (1.0 - math.exp(0.15 * (15.0 - 50.0)))) ** 2
    mu_nob = (0.0235 * 40.0 * (1.0 - math.exp(0.05 * (15.0 - 57.0)))) ** 2
    p10 = mu_aob * fa / (0.004 + fa + fa**2 / 1.0) * 0.1 / (0.1 + fna) * 1.0 / 1.6 * 100.0
    p11 = mu_nob * fna / (1e-6 + fna + fna**2 / 0.1) * 0.5 / (0.5 + fa) * 1.0 / 2.2 * 50.0

    assert jnp.allclose(rates, jnp.array([p10, p11, 0.028 * 100.0, 0.028 * 50.0]))


def test_nob_rate_scales_with_calibrated_free_ammonia_affinity():
    """
    Hiatt & Grady (2008) R10 and Guo & Vanrolleghem (2014), Table 3, set the NOB free-ammonia
    inhibition constant K_I10,FA; a larger constant must weaken inhibition by free ammonia.
    """
    values = dict.fromkeys(ASMG1_SCHEMA.names, 0.0)
    values.update(s_o=1.0, s_nh4=5.0, s_no2=2.0, x_aob=100.0, x_nob=50.0)
    state = jnp.array([values[name] for name in ASMG1_SCHEMA.names])
    base = ASMG1Params()

    p11_low = nitrifier_rates(state, jnp.array(15.0), replace(base, k_i10_fa=0.5))[1]
    p11_high = nitrifier_rates(state, jnp.array(15.0), replace(base, k_i10_fa=5.0))[1]

    temperature_k = 288.15
    fa = 5.0 * 10.0**7 / (math.exp(6344.0 / temperature_k) + 10.0**7)
    assert jnp.allclose(p11_high / p11_low, (5.0 / (5.0 + fa)) / (0.5 / (0.5 + fa)))
