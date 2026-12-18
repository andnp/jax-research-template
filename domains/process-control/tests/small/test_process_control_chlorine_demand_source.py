import jax
import jax.numpy as jnp
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import ConstantContext, Phase
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE, CHLORINE_DEMAND_TAU, ChlorineDemandSource
from process_control.units.chlorine_dose import ChlorineDoseSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative
from process_control_benchmarks.chlorine.composition import DIURNAL_TEMPERATURE_C


def _schema() -> ComponentSchema:
    return ComponentSchema(
        names=("free_chlorine", "demand", "ammonia_n", "turbidity", "organics"),
        particulate=(False, False, False, False, False),
        tss_factor=(0.0, 0.0, 0.0, 0.0, 0.0),
        bases=(
            ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2"),
            ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2-demand"),
            ComponentBasis("mg N/L", Quantity.PROXY, "N"),
            ComponentBasis("NTU", Quantity.PROXY, "NTU"),
            ComponentBasis("mg/L", Quantity.PROXY, "organics"),
        ),
    )


def _plant() -> ReactiveCSTR:
    schema = _schema()
    return ReactiveCSTR(
        schema,
        (
            ChlorineDemandSource(schema),
            ChlorineDoseSource.bind(schema, "free_chlorine", "dose"),
        ),
        temperature_input=False,
        projection=nonnegative,
        context=ConstantContext(DIURNAL_TEMPERATURE_C + 273.15, 101_325.0),
    )


def _feed(flow: float, components: jax.Array) -> Stream:
    return Stream(
        flow=jnp.asarray(flow),
        components=components,
        temperature_k=jnp.asarray(DIURNAL_TEMPERATURE_C + 273.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=_schema(),
        phase=Phase.LIQUID,
    )


def _params(volume_m3: float) -> ReactiveCSTRParams:
    return ReactiveCSTRParams(
        volume=volume_m3,
        source_params={CHLORINE_DEMAND_TAU: jnp.asarray(1.0), CHLORINE_BULK_DECAY_RATE: jnp.asarray(0.02)},
    )


def test_reactive_cstr_uses_the_inlet_flow_for_chlorine_dose() -> None:
    """
    The dose source uses the same inlet flow as dilution.
    No second flow input can disagree with the stream.
    """
    zero = jnp.zeros((len(_schema().names),))

    rate = _plant().derivatives(zero, {"in": _feed(3.0, zero)}, {"dose": jnp.asarray(2.0)}, _params(6.0), {})

    assert jnp.allclose(rate, jnp.asarray((1.0, 0.0, 0.0, 0.0, 0.0)))


def test_demand_source_combines_fast_consumption_and_bulk_decay() -> None:
    """
    The generic CSTR adds the mutable chlorine source rates to its dilution term.
    Fast demand and bulk decay retain their separate rates.
    """
    state = jnp.asarray((5.0, 2.0, 0.0, 0.0, 0.0))

    rate = _plant().derivatives(state, {"in": _feed(0.0, jnp.zeros_like(state))}, {"dose": jnp.asarray(0.0)}, _params(40.0), {})

    assert jnp.allclose(rate[:2], jnp.asarray((-2.1, -2.0)))


def test_chlorine_kinetic_rates_are_mutable_node_parameters() -> None:
    """A caller can vary the source rates through the ReactiveCSTR parameter pytree."""
    state = jnp.asarray((5.0, 2.0, 0.0, 0.0, 0.0))
    params = ReactiveCSTRParams(
        volume=40.0,
        source_params={CHLORINE_DEMAND_TAU: jnp.asarray(0.5), CHLORINE_BULK_DECAY_RATE: jnp.asarray(0.1)},
    )

    rate = _plant().derivatives(state, {"in": _feed(0.0, jnp.zeros_like(state))}, {"dose": jnp.asarray(0.0)}, params, {})

    assert jnp.allclose(rate[:2], jnp.asarray((-4.5, -4.0)))


def test_demand_source_attributes_ammonia_by_breakpoint_ratio() -> None:
    """
    Attribute the ammonia share of fast demand using the breakpoint Cl2-to-N mass ratio.
    """
    state = jnp.asarray((10.0, 7.6, 1.0, 0.0, 0.0))

    rate = _plant().derivatives(state, {"in": _feed(0.0, jnp.zeros_like(state))}, {"dose": jnp.asarray(0.0)}, _params(40.0), {})

    assert jnp.allclose(rate[2], jnp.asarray(-1.0))


def test_reactive_cstr_projects_inventory_to_nonnegative_concentrations() -> None:
    """
    The generic reactor projection keeps modeled concentrations in their nonnegative domain.
    """
    state = jnp.asarray((-1.0, 2.0, -0.5, 1.0, 0.0))

    projected = _plant().project(state, _params(40.0))

    assert jnp.allclose(projected, jnp.asarray((0.0, 2.0, 0.0, 1.0, 0.0)))
