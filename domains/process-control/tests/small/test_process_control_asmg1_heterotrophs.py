import math

import jax.numpy as jnp
from process_control.units.asmg1.heterotrophs import heterotroph_rates
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def _state(**values: float):
    defaults = dict.fromkeys(ASMG1_SCHEMA.names, 0.0)
    defaults.update(values)
    return jnp.array([defaults[name] for name in ASMG1_SCHEMA.names])


def _monod(substrate: float, half_saturation: float):
    return substrate / (half_saturation + substrate)


def _inhibition(substrate: float, inhibition_constant: float):
    return inhibition_constant / (inhibition_constant + substrate)


def test_rates_reproduce_the_guo_heterotroph_process_equations():
    """
    Guo (2014), Appendix E, pp. 189–190, defines heterotroph processes P1–P9.
    """
    params = ASMG1Params()
    state = _state(
        s_o=0.5,
        s_s=20.0,
        s_no3=3.0,
        s_no2=0.5,
        s_no=0.2,
        s_n2o=0.1,
        s_nd=1.0,
        x_s=30.0,
        x_h=1000.0,
        x_nd=2.0,
    )

    rates = heterotroph_rates(state, jnp.array(15.0), params)

    mu_h = (0.0625 * (15.0 + 20.0) * (1.0 - math.exp(0.3 * (15.0 - 50.0)))) ** 2
    kh = 2.89
    ka = 0.07
    p1 = kh * 30.0 * 1000.0 / (0.1 * 1000.0 + 30.0) * (
        _monod(0.5, 0.2) + 0.8 * _inhibition(0.5, 0.2) * _monod(3.5, 1.5)
    )
    p2 = kh * 2.0 * 1000.0 / (0.1 * 1000.0 + 30.0) * (
        _monod(0.5, 0.2) + 0.8 * _inhibition(0.5, 0.2) * _monod(3.5, 1.5)
    )
    p3 = ka * 1.0 * 1000.0
    p4 = mu_h * _monod(0.5, 0.2) * _monod(20.0, 15.0) * 1000.0
    p5 = mu_h * 0.3 * _monod(20.0, 20.0) * _inhibition(0.5, 0.2) * _monod(3.0, 1.5) * 1000.0
    p6 = (
        mu_h
        * 0.3
        * _monod(20.0, 20.0)
        * _inhibition(0.5, 0.2)
        * _monod(0.5, 0.3)
        * _inhibition(0.2, 0.5)
        * 1000.0
    )
    p7 = mu_h * 0.6 * _monod(20.0, 20.0) * _inhibition(0.5, 0.2) * 0.2 / (0.04 + 0.2 + 0.2**2 / 0.3) * 1000.0
    p8 = (
        mu_h
        * 0.8
        * _monod(20.0, 30.0)
        * _inhibition(0.5, 0.2)
        * _monod(0.1, 0.02)
        * _inhibition(0.2, 0.2)
        * 1000.0
    )
    expected = jnp.array([p1, p2, p3, p4, p5, p6, p7, p8, 0.3 * 1000.0])

    assert jnp.allclose(rates, expected)


def test_direct_anoxic_rates_remain_finite_at_zero_oxygen():
    """
    Guo (2014), Appendix E, pp. 189–190, has a singular printed P5–P8 ratio that must cancel at zero oxygen.
    """
    state = _state(s_s=20.0, s_no3=3.0, s_no2=0.5, s_no=0.2, s_n2o=0.1, x_h=1000.0)

    rates = heterotroph_rates(state, jnp.array(15.0), ASMG1Params())

    assert jnp.isfinite(rates).all()
    assert rates[3] == 0.0
    assert jnp.all(rates[4:8] > 0.0)
