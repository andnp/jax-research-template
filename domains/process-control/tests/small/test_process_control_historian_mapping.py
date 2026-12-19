"""Historian mapping declarations and interface validation."""

import pytest
from process_control.historian import HistorianMap, TagBinding
from process_control.instrumentation import ActuatorPort
from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, SensorSpec
from process_control.sysid.resampling import ResamplingMethod


def _interface() -> Interface:
    return Interface(
        actions=(ActionSpec("pump", (), "m3/h", 0.0, 100.0, ActuatorPort('pump')),),
        exogenous=(
            ExogenousSpec("inlet", "stream.inlet", fields={
                "flow": FieldSpec((), "m3/h", 0.0, 100.0),
                "components": FieldSpec((2,), ("mol/m3", "mol/m3"), (0.0, 0.0), (10.0, 10.0)),
                "temperature_k": FieldSpec((), "K", 250.0, 350.0),
                "pressure_pa": FieldSpec((), "Pa", 90_000.0, 110_000.0),
            }),
        ),
        sensors=(SensorSpec("level", (), "m", 0.0, 10.0, "tank.level"),),
    )


def test_mapping_validates_scalar_stream_fields_and_vector_elements() -> None:
    """Accept complete mapped values across interface categories.

    Stream fields and vector elements must cover each declared exogenous value.
    """
    historian = HistorianMap(
        "time",
        300.0,
        (
            TagBinding("flow", "m3/h", "exogenous.inlet.flow", "m3/h"),
            TagBinding("c0", "mol/s", "exogenous.inlet.components", "mol/m3", element_index=(0,)),
            TagBinding("c1", "mol/s", "exogenous.inlet.components", "mol/m3", element_index=(1,)),
            TagBinding("temp", "K", "exogenous.inlet.temperature_k", "K"),
            TagBinding("pressure", "Pa", "exogenous.inlet.pressure_pa", "Pa"),
            TagBinding("pump", "L/s", "action.pump", "m3/h", aggregation=ResamplingMethod.BUCKET_LAST),
            TagBinding("level", "cm", "sensor.level", "m"),
        ),
    )

    historian.validate(_interface())


def test_mapping_rejects_missing_exogenous_field() -> None:
    """Name an omitted exogenous field.

    A partial stream mapping must point to the target that needs a source tag.
    """
    historian = HistorianMap(
        "time",
        300.0,
        (TagBinding("flow", "m3/h", "exogenous.inlet.flow", "m3/h"),),
    )

    with pytest.raises(ValueError, match="missing required exogenous"):
        historian.validate(_interface())


@pytest.mark.parametrize(
    ("binding", "message"),
    [
        (TagBinding("flow", "m3/h", "exogenous.inlet.flow", "L/s"), "expects target_unit"),
        (TagBinding("flow", "m3/h", "exogenous.missing.flow", "m3/h"), "does not resolve"),
        (TagBinding("flow", "m3/h", "exogenous.inlet.flow", "m3/h", element_index=(0,)), "invalid element_index"),
    ],
)
def test_mapping_rejects_invalid_target_details(binding: TagBinding, message: str) -> None:
    """Reject invalid target metadata.

    Units, interface paths, and component indices must match their declarations.
    """
    historian = HistorianMap("time", 300.0, (binding,))

    with pytest.raises(ValueError, match=message):
        historian.validate(_interface())


def test_mapping_rejects_duplicate_writers() -> None:
    """Reject multiple source tags for one target.

    A target has a single canonical historian writer.
    """
    historian = HistorianMap(
        "time",
        300.0,
        (
            TagBinding("first", "m", "sensor.level", "m"),
            TagBinding("second", "m", "sensor.level", "m"),
        ),
    )

    with pytest.raises(ValueError, match="more than one writer"):
        historian.validate(_interface())


def test_mapping_requires_every_vector_element() -> None:
    """Reject incomplete vector-field coverage.

    Every scalar component needs exactly one mapped historian column.
    """
    historian = HistorianMap(
        "time",
        300.0,
        (
            TagBinding("flow", "m3/h", "exogenous.inlet.flow", "m3/h"),
            TagBinding("c0", "mol/s", "exogenous.inlet.components", "mol/m3", element_index=(0,)),
            TagBinding("temp", "K", "exogenous.inlet.temperature_k", "K"),
            TagBinding("pressure", "Pa", "exogenous.inlet.pressure_pa", "Pa"),
        ),
    )

    with pytest.raises(ValueError, match=r"components\[1\]"):
        historian.validate(_interface())


def test_mapping_resolves_dotted_interface_names() -> None:
    """Resolve interface names containing dots.

    Parse the longest declared name before interpreting a field suffix.
    """
    interface = Interface(
        actions=(),
        exogenous=(ExogenousSpec("plant.inlet", "stream.inlet", shape=(), unit="m3/h", low=0.0, high=100.0),),
        sensors=(),
    )

    HistorianMap(
        "time",
        300.0,
        (TagBinding("flow", "m3/h", "exogenous.plant.inlet", "m3/h"),),
    ).validate(interface)


def test_mapping_allows_explicit_source_to_target_unit_conversion() -> None:
    """Validate source and target units independently.

    An explicit finite affine conversion may connect differently named units.
    """
    interface = Interface(
        actions=(),
        exogenous=(ExogenousSpec("flow", "signal.flow", shape=(), unit="m3/h", low=0.0, high=100.0),),
        sensors=(),
    )

    HistorianMap(
        "time",
        300.0,
        (TagBinding("flow_lps", "L/s", "exogenous.flow", "m3/h", scale=3.6),),
    ).validate(interface)


def test_channel_only_mapping_validates_without_interface() -> None:
    """Allow channels used only by project-owned derivations.

    Such bindings do not need a model target or target unit.
    """
    historian = HistorianMap("time", 300.0, (TagBinding("fan_speed", "rpm", mode=True),))

    historian.validate()


def test_historian_uses_bucket_aggregation_methods() -> None:
    """Accept bucket aggregation names and reject causal sample-hold.

    Historian buckets aggregate samples independently from sysid resampling.
    """
    TagBinding("flow", "m3/h", aggregation=ResamplingMethod.MEAN)
    TagBinding("flow", "m3/h", aggregation=ResamplingMethod.BUCKET_LAST)

    with pytest.raises(ValueError, match="MEAN or BUCKET_LAST"):
        TagBinding("flow", "m3/h", aggregation=ResamplingMethod.LAST)


def test_mapping_rejects_incomplete_recorded_sensor_vectors() -> None:
    """Require every component when an array-valued sensor is recorded.

    A partial sensor vector cannot be reconstructed as a declared value.
    """
    interface = Interface(
        actions=(),
        exogenous=(),
        sensors=(SensorSpec("vector", (2,), "dimensionless", (0.0, 0.0), (1.0, 1.0), "source"),),
    )
    historian = HistorianMap(
        "time",
        300.0,
        (TagBinding("component", "unit", "sensor.vector", "dimensionless", element_index=(0,)),),
    )

    with pytest.raises(ValueError, match=r"vector\[1\]"):
        historian.validate(interface)


def test_mapping_requires_element_index_for_singleton_array_targets() -> None:
    """Treat every non-scalar shape as an indexed target, including shape one."""
    interface = Interface(
        actions=(),
        exogenous=(ExogenousSpec("vector", "signal.vector", shape=(1,), unit="dimensionless", low=(0.0,), high=(1.0,)),),
        sensors=(),
    )

    with pytest.raises(ValueError, match="needs element_index"):
        HistorianMap(
            "time",
            1.0,
            (TagBinding("value", "unit", "exogenous.vector", "dimensionless"),),
        ).validate(interface)

    HistorianMap(
        "time",
        1.0,
        (TagBinding("value", "unit", "exogenous.vector", "dimensionless", element_index=(0,)),),
    ).validate(interface)


def test_historian_map_requires_exact_nanosecond_period() -> None:
    """Reject sample periods that cannot map exactly to integer nanoseconds."""
    with pytest.raises(ValueError, match="integer number of nanoseconds"):
        HistorianMap("time", 0.1000000005, ())


def test_historian_map_rejects_unknown_source_timezone() -> None:
    """Report unknown time zones during mapping validation."""
    with pytest.raises(ValueError, match="unknown historian source_timezone"):
        HistorianMap("time", 1.0, (), source_timezone="No/Such_Zone")
