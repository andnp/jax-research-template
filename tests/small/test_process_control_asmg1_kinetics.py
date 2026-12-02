"""Tests for ASMG1 kinetics channel and process ordering."""

import jax.numpy as jnp
from process_control.units.asmg1.aob_denitrification import aob_denitrification_rates
from process_control.units.asmg1.heterotrophs import heterotroph_rates
from process_control.units.asmg1.kinetics import ASMG1_ACCESS, ASMG1Kinetics
from process_control.units.asmg1.nitrifiers import nitrifier_rates
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control.units.asmg1.stoichiometry import asmg1_stoichiometry


def test_asmg1_kinetics_uses_schema_order_and_p1_to_p15_order():
    """
    Guo (2014), Appendix E, pp. 189–190, orders the 15 rates P1 through P15.
    """
    params = ASMG1Params()
    state = jnp.array([2.0, 20.0, 3.0, 18.0, 1.0, 0.5, 0.2, 0.1, 4.0, 2.0, 5.0, 1.0, 30.0, 600.0, 50.0, 20.0, 10.0, 3.0])
    temperature_k = jnp.array(288.15)
    temperature_c = temperature_k - 273.15
    heterotrophs = heterotroph_rates(state, temperature_c, params)
    nitrifiers = nitrifier_rates(state, temperature_c, params)
    denitrification = aob_denitrification_rates(state, temperature_c, params)
    ordered = jnp.concatenate((heterotrophs, nitrifiers[:2], denitrification, nitrifiers[2:]))

    actual = ASMG1Kinetics().rates(state, temperature_k, params)

    assert tuple(requirement.name for requirement in ASMG1_ACCESS.reads) == ASMG1_SCHEMA.names
    assert tuple(requirement.name for requirement in ASMG1_ACCESS.writes) == ASMG1_SCHEMA.names
    assert actual.shape == (len(ASMG1_SCHEMA.names),)
    assert jnp.allclose(actual, (ordered / 24.0) @ asmg1_stoichiometry(params))
