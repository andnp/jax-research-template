import jax.numpy as jnp
import pytest
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemand, FreeChlorineDemandParams
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA


def test_free_chlorine_demand_saturates_and_transfers_loss_to_chloride() -> None:
    """At half saturation the demand rate is half its maximum and appears as chloride."""
    chlorine = LIQUID_SCHEMA.index("free_chlorine")
    chloride = LIQUID_SCHEMA.index("chloride")
    state = jnp.zeros(len(LIQUID_SCHEMA.names)).at[chlorine].set(0.1)
    params = FreeChlorineDemandParams(rate_mol_per_m3_h=0.5, half_saturation_mol_per_m3=0.1)

    rates = FreeChlorineDemand().add_to(
        jnp.zeros_like(state), state, params.signals(), jnp.array(298.15), jnp.asarray(0.0), jnp.asarray(1.0)
    )

    assert rates[chlorine] == pytest.approx(-0.25)
    assert rates[chloride] == pytest.approx(0.25)
