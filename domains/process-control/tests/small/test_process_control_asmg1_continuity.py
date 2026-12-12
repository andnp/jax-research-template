"""Continuity tests for the ASMG1 Petersen matrix."""

import jax.numpy as jnp
from process_control.conservation.continuity import continuity_residuals
from process_control.units.asmg1.composition import asmg1_conservation_composition
from process_control.units.asmg1.parameters import ASMG1Params
from process_control.units.asmg1.stoichiometry import asmg1_stoichiometry


def test_every_asmg1_process_closes_cod_nitrogen_and_charge():
    """
    Guo (2014), Appendix D, pp. 185–187 and Appendix F, p. 191; charge follows Gujer & Larsen (1995).
    """
    params = ASMG1Params()
    stoichiometry = asmg1_stoichiometry(params)
    composition = asmg1_conservation_composition(params)

    residuals = continuity_residuals(stoichiometry, composition)

    assert residuals.shape == (15, 3)
    assert jnp.allclose(residuals, jnp.zeros((15, 3)), atol=5e-6)
