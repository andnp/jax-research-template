import pytest
from process_control.authoring import (
    Action,
    Equipment,
    EquipmentField,
    EquipmentPort,
    Measurement,
    Plant,
    Transfer,
    TransferTiming,
    convert_unit,
)
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import Phase, PortSpec, PrescribedContext
from process_control.flowsheet import Mixer
from process_control.integration_policy import finite_only_policy


def test_engineering_units_convert_to_kernel_units_once() -> None:
    """Convert authoring seconds and engineering lengths into the kernel's hour and metre units."""
    assert convert_unit(2.0, "s", "h") == pytest.approx(2.0 / 3600.0)
    assert convert_unit(44.5, "mm", "m") == pytest.approx(0.0445)
    assert convert_unit(20.0, "degC", "K") == pytest.approx(293.15)


def test_unit_conversion_rejects_incompatible_dimensions() -> None:
    """Reject dimensionally invalid values instead of silently scaling them."""
    with pytest.raises(ValueError, match="cannot convert"):
        convert_unit(2.0, "s", "m")


def test_plant_compiles_equipment_and_explicit_shared_action_routes() -> None:
    """Compile declared units through the kernel while requiring explicit shared signal routes."""
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    port = PortSpec(schema, Phase.LIQUID)
    action = Action("shared.temperature", "K")
    mixers = tuple(
        Equipment(
            name,
            Mixer(port, ("left", "right"), PrescribedContext(101325.0)),
            None,
            finite_only_policy(),
            actions={"temperature_k": action},
        )
        for name in ("M1", "M2")
    )
    measurements = (Measurement("LT1", EquipmentField("M1", "out.level"), "m", lag_s=0.5),)
    transfers = (Transfer(EquipmentPort("M1", "out"), EquipmentPort("M2", "left")),)
    plant = Plant(
        mixers,
        transfers,
        {"feed_1": EquipmentPort("M1", "left"), "feed_2": EquipmentPort("M1", "right"), "feed_3": EquipmentPort("M2", "right")},
        {"product": EquipmentPort("M2", "out")},
        measurements,
    )

    flowsheet = plant.compile()

    assert tuple(flowsheet.nodes) == ("M1", "M2")
    assert flowsheet.routes["M1"]["temperature_k"] == "shared.temperature"
    assert flowsheet.routes["M2"]["temperature_k"] == "shared.temperature"


def test_plant_keeps_interval_start_transfer_timing_explicit() -> None:
    """Do not compile a sampled transfer as a stage-resolved connection."""
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    mixer = Mixer(PortSpec(schema, Phase.LIQUID), ("left", "right"), PrescribedContext(101325.0))
    equipment = Equipment("M", mixer, None, finite_only_policy())
    plant = Plant(
        (equipment,),
        (Transfer(EquipmentPort("M", "left"), EquipmentPort("M", "right"), TransferTiming.INTERVAL_START),),
        {"feed": EquipmentPort("M", "left")},
        {"product": EquipmentPort("M", "out")},
    )

    with pytest.raises(NotImplementedError, match="interval-start transfers"):
        plant.compile()
