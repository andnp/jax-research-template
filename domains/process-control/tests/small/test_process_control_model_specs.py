import pytest

from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, SensorSpec


def test_interface_accepts_named_signal_and_stream_specs():
    """An interface distinguishes a signal array from a complete external stream mapping."""
    inlet_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 100.0),
        "components": FieldSpec((1,), ("kg/m3",), (0.0,), (1.0,)),
        "temperature_k": FieldSpec((), "K", 250.0, 350.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }

    interface = Interface(
        actions=(ActionSpec("outlet", (), "m3/h", 0.0, 150.0, "outlet.command"),),
        exogenous=(
            ExogenousSpec("inlet", "inlet", fields=inlet_fields),
            ExogenousSpec("temperature", "temperature_k", (), "K", 250.0, 350.0),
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
        ExogenousSpec("inlet", "feed", fields={"flow": FieldSpec((), "m3/h", 0.0, 1.0)})


def test_interface_rejects_duplicate_names_within_a_category():
    """Duplicate names would make the named model boundary ambiguous."""
    duplicate = ActionSpec("outlet", (), "m3/h", 0.0, 1.0, "pump.command")
    with pytest.raises(ValueError, match="action names must be unique"):
        Interface((duplicate, duplicate), (), ())
