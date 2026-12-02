"""Temperature and pH behavior checks for ASMG1 kinetics."""

from dataclasses import replace

import jax.numpy as jnp
from process_control.units.asmg1.heterotrophs import heterotroph_rates
from process_control.units.asmg1.nitrifiers import nitrifier_rates
from process_control.units.asmg1.parameters import ASMG1Params


def test_reference_temperature_and_configured_ph_are_applied():
    """
    Guo (2014), Eq. 2.4 p. 19 and Table 4.2 pp. 118–121, set temperature laws; pH is a configurable fill.
    """
    state = jnp.array([2.0, 20.0, 3.0, 18.0, 1.0, 0.5, 0.2, 0.1, 4.0, 2.0, 5.0, 1.0, 30.0, 600.0, 50.0, 20.0, 10.0, 3.0])
    params = ASMG1Params()
    hetero_15 = heterotroph_rates(state, jnp.array(15.0), params)
    hetero_25 = heterotroph_rates(state, jnp.array(25.0), params)
    nitrifier_15 = nitrifier_rates(state, jnp.array(15.0), params)
    nitrifier_25 = nitrifier_rates(state, jnp.array(25.0), params)
    different_ph = nitrifier_rates(state, jnp.array(15.0), replace(params, ph=8.0))

    assert jnp.allclose(hetero_25[2] / hetero_15[2], params.theta_ka**10)
    assert jnp.allclose(nitrifier_25[2] / nitrifier_15[2], params.theta_baob**10)
    assert not jnp.allclose(nitrifier_15[:2], different_ph[:2])
