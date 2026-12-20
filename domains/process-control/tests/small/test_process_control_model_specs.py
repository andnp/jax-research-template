import jax
import jax.numpy as jnp
import pytest
from process_control.authoring import Action, Exogenous, Measurement, PIDLoop
from process_control.fields import InputFieldSpec
from process_control.flowsheet import FlowsheetReport
from process_control.instrumentation import (
    RampLimitedPump,
)
from process_control.measurements import (
    SignalReference,
    StateReference,
)
from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec
from process_control.unit_registry import UnitDefinition, unit_definition, validate_unit
from process_control.units.anaerobic_digester import digester_liquid_schema


def test_interface_accepts_named_signal_and_stream_specs():
    """An interface distinguishes a signal array from a complete external stream mapping."""
    inlet_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 100.0),
        "components": FieldSpec((1,), ("kg/m3",), (0.0,), (1.0,)),
        "temperature_k": FieldSpec((), "K", 250.0, 350.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }

    interface = Interface(
        actions=(ActionSpec("outlet", (), "m3/h", 0.0, 150.0, "m3/h", 0.0, 150.0),),
        exogenous=(
            ExogenousSpec("inlet", "inlet", None, fields=inlet_fields),
            ExogenousSpec("temperature", "temperature_k", "K", (), "K", 250.0, 350.0),
        ),
        sensors=(SensorSpec("level", (), "m", 0.0, 5.0, "tank.level"),),
    )

    assert interface.exogenous[0].fields == inlet_fields
    assert interface.exogenous[1].shape == ()


def test_field_bounds_are_checked_elementwise():
    """Array-valued bounds must be ordered at every declared component."""
    with pytest.raises(ValueError, match="elementwise"):
        FieldSpec((2,), ("mol/m3", "mol/m3"), (0.0, 2.0), (1.0, 1.0))


def test_stream_exogenous_requires_all_stream_fields():
    """An inlet mapping cannot omit physical fields from the stream contract."""
    with pytest.raises(ValueError, match="flow, components"):
        ExogenousSpec("inlet", "feed", None, fields={"flow": FieldSpec((), "m3/h", 0.0, 1.0)})


def test_signal_exogenous_requires_its_target_field_unit() -> None:
    """A signal schedule cannot silently treat its source unit as the target field unit."""
    with pytest.raises(ValueError, match="signal exogenous specs need a field unit"):
        ExogenousSpec("feed", "signal.feed", None, shape=(), unit="L/min", low=0.0, high=100.0)


def test_interface_rejects_duplicate_names_within_a_category():
    """Duplicate names would make the named model boundary ambiguous."""
    duplicate = ActionSpec("outlet", (), "m3/h", 0.0, 1.0, "m3/h", 0.0, 1.0)
    with pytest.raises(ValueError, match="action names must be unique"):
        Interface((duplicate, duplicate), (), ())


def test_params_are_one_named_jax_pytree():
    """Node and instrument parameters remain dynamic leaves in one stable named tree."""
    params = Params(nodes={"tank": {"area": jnp.array(60.0)}}, instruments={"level": {"noise": jnp.array(0.02)}})

    leaves = jax.tree.leaves(params)

    assert len(leaves) == 2
    assert jnp.array_equal(leaves[0], 60.0)
    assert jnp.array_equal(leaves[1], 0.02)


def test_declarations_reject_unknown_units_with_nearest_known_label() -> None:
    """Reject unknown unit labels at every plant declaration boundary.

    The error should identify a nearby registered unit label.
    """
    with pytest.raises(ValueError, match=r"unknown unit 'm3h'; nearest known unit is 'm3/h'"):
        FieldSpec((), "m3h", 0.0, 1.0)

    with pytest.raises(ValueError, match="unknown unit.*nearest known unit"):
        Measurement("level", SignalReference("level"), "furlongs")

    with pytest.raises(ValueError, match="unknown unit.*nearest known unit"):
        Action("pump", "furlongs")

    with pytest.raises(ValueError, match="unknown unit.*nearest known unit"):
        Exogenous("ambient", "furlongs", 0.0, 1.0)

    with pytest.raises(ValueError, match="unknown unit.*nearest known unit"):
        PIDLoop("loop", "level", "furlongs", None, RampLimitedPump(), None)


def test_measurement_references_resolve_typed_state_and_signal_values() -> None:
    """State paths and routed signals resolve to the declared physical values."""
    state = StateReference("tank", "m3", ("volume_m3",))
    signal = SignalReference("pump.output", scale=2.0)

    report = FlowsheetReport({}, {}, {}, {})
    state_value = state.resolve({"tank": {"volume_m3": jnp.asarray(4.0)}}, {}, {}, report)
    signal_value = signal.resolve({}, {}, {"pump.output": jnp.asarray(3.0)}, report)

    assert jnp.array_equal(state_value, 4.0)
    assert jnp.array_equal(signal_value, 6.0)




def test_unit_registry_stores_dimension_and_si_scale() -> None:
    """Keep representative labels mapped to dimensions and SI scale factors."""
    assert unit_definition("m3/h") == UnitDefinition("volume_flow", 1.0 / 3600.0)
    assert unit_definition("L/min") == UnitDefinition("volume_flow", 1e-3 / 60.0)
    assert unit_definition("mg/L") == UnitDefinition("mass_concentration", 1e-3)
    assert unit_definition("g") == UnitDefinition("mass", 1e-3)
    assert unit_definition("°C·h") == UnitDefinition("temperature_time", 3600.0)
    assert unit_definition("kW") == UnitDefinition("power", 1000.0)


def test_unit_registry_accepts_second_and_minute_as_time_units() -> None:
    """Accept authoring-boundary time labels in seconds and minutes beside hours."""
    assert unit_definition("s") == UnitDefinition("time", 1.0)
    assert unit_definition("min") == UnitDefinition("time", 60.0)


def test_unit_registry_keeps_basis_qualifiers_in_the_dimension() -> None:
    """Stop qualified and bare labels, or different bases, from sharing a dimension."""
    assert unit_definition("mg N/L").dimension != unit_definition("mg/L").dimension
    assert unit_definition("mg N/L").dimension != unit_definition("mg O2/L").dimension
    assert unit_definition("mg/L as Cl2").dimension != unit_definition("mg/L").dimension
    assert unit_definition("kg N").dimension != unit_definition("kg").dimension
    assert unit_definition("mg CO2/L") == UnitDefinition("mass_concentration[CO2]", 1e-3)


def test_digester_liquid_basis_labels_are_registered() -> None:
    """Every digester liquid channel declares a registered basis label."""
    for basis in digester_liquid_schema().bases:
        validate_unit(basis.unit)


@pytest.mark.parametrize(("label", "offset"), [("degC", 273.15), ("K", 0.0)])
def test_unit_registry_records_temperature_offsets(label: str, offset: float) -> None:
    """Keep Celsius affine so that it cannot be converted to kelvin by scale alone."""
    assert unit_definition(label).offset == offset
    assert unit_definition(label).scale == 1.0


def test_input_field_can_declare_units_per_array_column() -> None:
    """Describe packed input array columns with their own physical units.

    Reject a unit tuple whose length differs from the array's final dimension.
    """
    signal = InputFieldSpec((3,), ("m3/h", "mol/m3", "K"))

    assert signal.unit == ("m3/h", "mol/m3", "K")
    with pytest.raises(ValueError, match="unit labels must match the final signal dimension"):
        InputFieldSpec((3,), ("m3/h", "K"))
