import jax.numpy as jnp
from process_control.fields import Phase
from process_control.streams import Stream
from process_control.units.gas_liquid_contactor import ContactorParams, GasInlet
from process_control.units.h2s_scrubber.column import process_column, relaxation_average
from process_control.units.h2s_scrubber.contactor import ContactorParams, GasInlet
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA


def test_column_mixes_liquor_before_gas_contact() -> None:
    """The column evaluates gas removal against the mixed recirculation liquor."""
    components = jnp.zeros(len(LIQUID_SCHEMA.names))
    components = components.at[LIQUID_SCHEMA.index("sodium")].set(100.0)
    components = components.at[LIQUID_SCHEMA.index("chloride")].set(100.0)
    recirculation = Stream(jnp.array(50.0), components, jnp.array(298.15), jnp.array(101325.0), LIQUID_SCHEMA, Phase.LIQUID)
    zero = jnp.zeros(len(LIQUID_SCHEMA.names))
    caustic = Stream(jnp.array(0.0), zero, jnp.array(298.15), jnp.array(101325.0), LIQUID_SCHEMA, Phase.LIQUID)
    bleach = Stream(jnp.array(0.0), zero, jnp.array(298.15), jnp.array(101325.0), LIQUID_SCHEMA, Phase.LIQUID)

    result = process_column(
        recirculation,
        caustic,
        bleach,
        GasInlet(jnp.array(500.0), jnp.array(50.0), jnp.array(25.0)),
        jnp.array(298.15),
        jnp.array(101325.0),
        0.8,
        ContactorParams(),
    )

    assert jnp.allclose(result.stream.flow, 50.0)
    assert bool(jnp.isfinite(result.removal.outlet_h2s_ppm))
    assert bool(jnp.isfinite(result.hydroxide))


def test_relaxation_average_has_the_zero_and_finite_rate_limits() -> None:
    """The within-step average tends to one at zero relaxation and follows the exponential law otherwise."""
    values = relaxation_average(jnp.array([0.0, 2.0]))

    assert jnp.allclose(values, jnp.array([1.0, -jnp.expm1(-2.0) / 2.0]))
