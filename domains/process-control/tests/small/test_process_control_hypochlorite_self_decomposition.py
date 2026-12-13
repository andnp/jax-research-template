"""Second-order hypochlorite self-decomposition against Gordon, Adam & Bubnis (1995) and the chlorine balance."""

import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.hypochlorite_self_decomposition import HypochloriteSelfDecomposition
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA

REFERENCE_TEMPERATURE_K = 298.15
PAPER_RATE_CONSTANT_PER_M_PER_S = 1.01e-8
MOL_PER_M3_PER_H_PER_M_PER_S = 1000.0 * 3600.0


def _change(free_chlorine_mol_per_m3: float, sodium_mol_per_m3: float) -> jnp.ndarray:
    state = (
        jnp.zeros(len(LIQUID_SCHEMA.names))
        .at[LIQUID_SCHEMA.index("free_chlorine")]
        .set(free_chlorine_mol_per_m3)
        .at[LIQUID_SCHEMA.index("sodium")]
        .set(sodium_mol_per_m3)
    )
    return HypochloriteSelfDecomposition().add_to(
        jnp.zeros_like(state), state, {}, jnp.asarray(REFERENCE_TEMPERATURE_K), jnp.asarray(0.0), jnp.asarray(1.0)
    )


def _component(change: jnp.ndarray, name: str) -> float:
    return float(change[LIQUID_SCHEMA.index(name)])


class TestRateLaw:
    def test_infinite_dilution_rate_constant_matches_the_paper_at_25_c(self):
        """At zero ionic strength and 25 C the loss of 1 M free chlorine gives the paper's 1.01e-8 M^-1 s^-1."""
        change = _change(free_chlorine_mol_per_m3=1000.0, sodium_mol_per_m3=0.0)
        rate_constant = -_component(change, "free_chlorine") / MOL_PER_M3_PER_H_PER_M_PER_S

        assert rate_constant == pytest.approx(PAPER_RATE_CONSTANT_PER_M_PER_S, rel=1e-2)


class TestProductBalance:
    def test_chlorine_atoms_leave_hypochlorite_as_chlorate_or_chloride(self):
        """Each OCl- lost reappears once as ClO3- or Cl-, so the chlorine total is conserved."""
        change = _change(free_chlorine_mol_per_m3=2000.0, sodium_mol_per_m3=500.0)
        lost = -_component(change, "free_chlorine")
        chlorate = _component(change, "chlorate")
        chloride = _component(change, "chloride")

        assert lost > 0.0
        assert chlorate > 0.0
        assert chloride > 0.0
        assert chlorate + chloride == pytest.approx(lost, rel=1e-5)


class TestSumpNegligibility:
    def test_decomposition_is_negligible_at_millimolar_chlorine_in_a_sodium_salt_liquor(self):
        """At 1 mol/m3 free chlorine and 0.5 M sodium the loss stays below 1e-6 mol/m3/h, so the sump can ignore it."""
        change = _change(free_chlorine_mol_per_m3=1.0, sodium_mol_per_m3=500.0)

        assert -_component(change, "free_chlorine") < 1e-6
