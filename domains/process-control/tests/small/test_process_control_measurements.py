import jax.numpy as jnp
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import Phase, StreamField
from process_control.flowsheet import FlowsheetReport, Port
from process_control.measurements import (
    ConstantReference,
    DiagnosticReference,
    IndexReference,
    RatioReference,
    ScaleReference,
    SignalReference,
    StateReference,
    StreamLocation,
    StreamReference,
    SumReference,
    TotalSolidsReference,
    TupleReference,
)
from process_control.streams import Stream


def test_state_and_signal_measurements_resolve_values() -> None:
    """Typed state paths, routed signals, and constants resolve declared values."""
    report = FlowsheetReport({}, {}, {}, {})
    state = IndexReference(StateReference("tank", "kg", ("amounts",)), 1)
    signal = SignalReference("pump.output", 2.0)

    state_value = state.resolve({"tank": {"amounts": jnp.asarray((1.0, 4.0))}}, {}, {}, report)
    signal_value = signal.resolve({}, {}, {"pump.output": jnp.asarray(3.0)}, report)
    constant_value = ConstantReference(7.0, "dimensionless").resolve({}, {}, {}, report)

    assert jnp.array_equal(state_value, 4.0)
    assert jnp.array_equal(signal_value, 6.0)
    assert jnp.array_equal(constant_value, 7.0)


def test_stream_and_composed_measurements_resolve_values() -> None:
    """Stream fields, diagnostics, solids, and algebraic reference compositions resolve consistently."""
    schema = ComponentSchema(
        ("soluble", "suspended"),
        (False, True),
        (0.0, 1.0),
        (
            ComponentBasis("kg/m3", Quantity.SPECIES, "soluble"),
            ComponentBasis("kg/m3", Quantity.SPECIES, "suspended"),
        ),
    )
    stream = Stream(jnp.asarray(5.0), jnp.asarray((2.0, 3.0)), jnp.asarray(293.15), jnp.asarray(101_325.0), schema, Phase.LIQUID)
    port = Port("tank", "out")
    report = FlowsheetReport(
        {"product": stream},
        {port: stream},
        {},
        {("membrane", "tmp_pa"): jnp.asarray(42.0)},
    )
    plant = {"tank": jnp.asarray((2.0, 6.0))}
    inlets = {"feed": stream}
    inputs = {"q": jnp.asarray(4.0)}
    component = StreamReference(StreamLocation.INLET, "feed", StreamField.COMPONENTS, 1)
    total_solids = TotalSolidsReference(
        StreamReference(StreamLocation.FLOWSHEET_PORT, port, StreamField.COMPONENTS), schema
    )
    state_sum = SumReference((IndexReference(StateReference("tank", "kg"), 0), IndexReference(StateReference("tank", "kg"), 1)))
    pair = TupleReference((ScaleReference(SignalReference("q"), 0.5, "m3/h"), RatioReference(state_sum, ConstantReference(4.0, "kg"))))

    assert jnp.array_equal(component.resolve(plant, inlets, inputs, report), 3.0)
    assert jnp.array_equal(total_solids.resolve(plant, inlets, inputs, report), 3.0)
    assert jnp.array_equal(DiagnosticReference("membrane", "tmp_pa", "Pa").resolve(plant, inlets, inputs, report), 42.0)
    assert jnp.array_equal(pair.resolve(plant, inlets, inputs, report), jnp.asarray((2.0, 2.0)))
