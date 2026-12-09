import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation


def test_sulfide_oxidation_keeps_the_sulfate_branch_stoichiometry() -> None:
    """A mole of sulfide consumes four chlorine and yields sulfate and chloride."""
    amounts = jnp.zeros(len(LIQUID_SCHEMA.names)).at[LIQUID_SCHEMA.index("total_sulfide")].set(1.0)
    amounts = amounts.at[LIQUID_SCHEMA.index("free_chlorine")].set(4.0)

    result, _ = oxidation(1.0).transform_amounts(amounts)

    assert result[LIQUID_SCHEMA.index("total_sulfide")] == 0.0
    assert result[LIQUID_SCHEMA.index("total_sulfate")] == pytest.approx(1.0)
    assert result[LIQUID_SCHEMA.index("chloride")] == pytest.approx(4.0)


def test_sulfide_oxidation_keeps_the_elemental_sulfur_branch_yield() -> None:
    """One eighth mole of S8 is stored as one mole of elemental sulfur equivalents."""
    amounts = jnp.zeros(len(LIQUID_SCHEMA.names)).at[LIQUID_SCHEMA.index("total_sulfide")].set(1.0)
    amounts = amounts.at[LIQUID_SCHEMA.index("free_chlorine")].set(1.0)

    result, _ = oxidation(0.0).transform_amounts(amounts)

    assert result[LIQUID_SCHEMA.index("elemental_sulfur")] == pytest.approx(1.0)
    assert result[LIQUID_SCHEMA.index("chloride")] == pytest.approx(1.0)
