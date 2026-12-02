import jax.numpy as jnp
from process_control.units.scrubber_liquid_chemistry import LIQUID_SCHEMA
from process_control.units.scrubber_sump import (
    absorbed_load,
    heat_balance,
    initial_sump,
    makeup_and_evaporation_streams,
)


def test_absorbed_load_preserves_the_sulfide_and_carbonate_bookkeeping() -> None:
    """Retained sulfide is booked as thiosulfate while the remainder stays free sulfide."""
    load = absorbed_load(jnp.array(2.0), jnp.array(4.0), jnp.array(0.5))

    assert jnp.allclose(load[LIQUID_SCHEMA.index("total_sulfide")], 1.0)
    assert jnp.allclose(load[LIQUID_SCHEMA.index("thiosulfate")], 0.5)
    assert jnp.allclose(load[LIQUID_SCHEMA.index("total_carbonate")], 4.0)


def test_initial_sump_builds_the_configured_liquid_inventory() -> None:
    """The sump initializes the configured volume and chemistry on the oxidation basis."""
    sump = initial_sump(10.0, 0.8, 2.7, 30.0, 0.1)

    assert jnp.allclose(sump.volume_m3, 10.0)
    assert bool(jnp.all(jnp.isfinite(sump.amount_coordinates)))


def test_heat_balance_preserves_temperature_and_overflow_order() -> None:
    """Gas heat relaxes the sump temperature while liquid inflows determine overflow."""
    temperature, overflow = heat_balance(
        jnp.array(0.0),
        jnp.array(20.0),
        jnp.array(25.0),
        jnp.array(10.0),
        jnp.array(10.0),
        jnp.array(10.2),
        jnp.array(0.5),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.array(-0.1),
        jnp.array(1.0),
    )

    assert jnp.allclose(temperature, 25.0)
    assert jnp.allclose(overflow, 0.2)


def test_makeup_and_evaporation_streams_keep_their_original_units() -> None:
    """Makeup converts L/min to m³/h and evaporation removes gas-carried water."""
    makeup, evaporation = makeup_and_evaporation_streams(
        jnp.array(10.0),
        jnp.array(5.0),
        jnp.array(298.15),
        jnp.array(101325.0),
        jnp.array(100.0),
        jnp.array(10.0),
    )

    assert jnp.allclose(makeup.flow, 10.0 * 60.0 / 1000.0)
    assert jnp.allclose(makeup.components[LIQUID_SCHEMA.index("sodium")], 5.0)
    assert jnp.allclose(makeup.components[LIQUID_SCHEMA.index("total_carbonate")], 5.0)
    assert jnp.allclose(evaporation.flow, -100.0 * 10.0 / 1e6)
