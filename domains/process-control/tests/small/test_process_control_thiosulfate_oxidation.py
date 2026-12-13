import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidation, ThiosulfateOxidationParams


def test_thiosulfate_oxidation_preserves_the_four_to_two_to_four_yield() -> None:
    """One reaction extent consumes one thiosulfate and four chlorine, yielding two sulfate and four chloride."""
    index = LIQUID_SCHEMA.index
    state = jnp.zeros(len(LIQUID_SCHEMA.names)).at[index("thiosulfate")].set(1.0).at[index("free_chlorine")].set(1.0)
    params = ThiosulfateOxidationParams(rate_m3_per_mol_h=0.1)

    rates = ThiosulfateOxidation().add_to(
        jnp.zeros_like(state), state, params.signals(), jnp.array(298.15), jnp.asarray(0.0), jnp.asarray(1.0)
    )

    assert rates[index("thiosulfate")] == pytest.approx(-0.1)
    assert rates[index("total_sulfate")] == pytest.approx(0.2)
    assert rates[index("free_chlorine")] == pytest.approx(-0.4)
    assert rates[index("chloride")] == pytest.approx(0.4)
