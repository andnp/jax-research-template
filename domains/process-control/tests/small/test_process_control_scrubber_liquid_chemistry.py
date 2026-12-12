import jax.numpy as jnp
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.units.h2s_scrubber.liquor import LIQUID_BASIS, LIQUID_SCHEMA
from process_control.units.h2s_scrubber.orp import liquor_readings
from process_control.units.h2s_scrubber.speciation import speciate
from process_control.units.h2s_scrubber.stocks import caustic_stock


def test_liquor_schema_keeps_the_transport_basis_order() -> None:
    """The chemistry basis and stream schema use the same component ordering."""
    assert LIQUID_SCHEMA.names == LIQUID_BASIS.names
    assert LIQUID_SCHEMA.names == (
        "sodium",
        "chloride",
        "chlorate",
        "free_chlorine",
        "total_carbonate",
        "total_sulfide",
        "total_sulfate",
        "elemental_sulfur",
        "thiosulfate",
    )


def test_caustic_stock_and_charge_balance_keep_the_known_ph() -> None:
    """Dilute caustic stock yields 1 mol/m3 hydroxide at pH 11 and 25 C."""
    stock = caustic_stock(40.0 / 1_515_000.0, 1.515, 298.15).components(LIQUID_SCHEMA)
    result = speciate(stock, 298.15)

    assert bool(result.converged)
    assert jnp.allclose(result.ph, 11.0, atol=0.01)


def test_liquor_readings_return_ph_and_calibrated_orp() -> None:
    """The joint reading reports alkaline pH and a finite calibrated redox potential."""
    concentrations = caustic_stock(40.0 / 1_515_000.0, 1.515, 298.15).components(LIQUID_SCHEMA)
    ph, orp, _, _ = liquor_readings(concentrations, jnp.asarray(25.0), ElectrodeCalibration(-400.0, 1.0))

    assert jnp.allclose(ph, 11.0, atol=0.01)
    assert bool(jnp.isfinite(orp))
