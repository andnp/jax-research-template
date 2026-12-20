import jax
import jax.numpy as jnp
import pytest
from process_control._jax_dataclass import jax_dataclass
from process_control.authoring import (
    Action,
    Equipment,
    EquipmentPort,
    Fitted,
    Inlet,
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
from process_control.measurements import ScaleReference, StateReference
from process_control.units.holdup import HoldupParams, ThrottledDraw, ThrottledDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry


@jax_dataclass
class FittedParams:
    cd: float | Fitted
    roughness: float


def test_engineering_units_convert_to_kernel_units_once() -> None:
    """Convert authoring seconds and engineering lengths into the kernel's hour and metre units."""
    assert convert_unit(2.0, "s", "h") == pytest.approx(2.0 / 3600.0)
    assert convert_unit(44.5, "mm", "m") == pytest.approx(0.0445)
    assert convert_unit(20.0, "degC", "K") == pytest.approx(293.15)


def test_unit_conversion_between_equal_labels_is_exact() -> None:
    """Converting a label to itself returns the value, not a round trip through SI."""
    value = 0.9014274576114836
    assert (value * 3600.0) / 3600.0 != value
    with jax.enable_x64(True):
        assert float(convert_unit(value, "h", "h")) == value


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
            inputs={"temperature_k": action},
        )
        for name in ("M1", "M2")
    )
    measurements = (Measurement("LT1", StateReference("M1", "m", ("level",)), "m"),)
    transfers = (Transfer(EquipmentPort("M1", "out"), EquipmentPort("M2", "left")),)
    plant = Plant(
        mixers,
        transfers,
        {"feed_1": Inlet(EquipmentPort("M1", "left")), "feed_2": Inlet(EquipmentPort("M1", "right")), "feed_3": Inlet(EquipmentPort("M2", "right"))},
        {"product": EquipmentPort("M2", "out")},
        measurements,
    )

    flowsheet = plant.compile()

    assert tuple(flowsheet.nodes) == ("M1", "M2")
    assert flowsheet.routes["M1"]["temperature_k"] == "M1.temperature_k"
    assert flowsheet.routes["M2"]["temperature_k"] == "M1.temperature_k"


def test_stage_outlet_cannot_be_declared_interval_start() -> None:
    """An outlet resolved at integration stages has no interval-start sample to hold."""
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    mixer = Mixer(PortSpec(schema, Phase.LIQUID), ("left", "right"), PrescribedContext(101325.0))
    equipment = (Equipment("M", mixer, None, finite_only_policy()), Equipment("N", mixer, None, finite_only_policy()))
    plant = Plant(
        equipment,
        (Transfer(EquipmentPort("M", "out"), EquipmentPort("N", "left"), TransferTiming.INTERVAL_START),),
        {"feed": Inlet(EquipmentPort("M", "left")), "other": Inlet(EquipmentPort("M", "right")), "third": Inlet(EquipmentPort("N", "right"))},
        {"product": EquipmentPort("N", "out")},
    )

    with pytest.raises(ValueError, match="interval_start but its source is resolved at integration stages"):
        plant.compile()


def _recycle_plant(timing: TransferTiming) -> Plant:
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    vessel = VariableHoldup(
        schema,
        inlets=("feed", "return"),
        draws=("recycle",),
        held_draw_laws={"recycle": ThrottledDraw()},
        context=PrescribedContext(pressure_pa=101325.0),
    )
    params = HoldupParams(
        v_min_m3=0.0,
        geometry=PrismaticGeometry(2.0),
        draw_law_params={"recycle": ThrottledDrawParams(0.6, 0.5 / 60.0, 4.0)},
    )
    mixer = Mixer(PortSpec(schema, Phase.LIQUID), ("left", "right"), PrescribedContext(101325.0))
    return Plant(
        (Equipment("V", vessel, params, holdup_policy(vessel)), Equipment("M", mixer, None, finite_only_policy())),
        (
            Transfer(EquipmentPort("V", "recycle"), EquipmentPort("M", "left"), timing),
            Transfer(EquipmentPort("M", "out"), EquipmentPort("V", "return")),
        ),
        {"feed": Inlet(EquipmentPort("V", "feed")), "makeup": Inlet(EquipmentPort("M", "right"))},
        {},
    )


def test_interval_start_transfer_holds_its_source_sample() -> None:
    """A held draw's transfer compiles its source as the step sampler of the held flow."""
    node = _recycle_plant(TransferTiming.INTERVAL_START).compile().nodes["V"]

    assert node.step_sampler is node.unit
    assert node.sampled_inputs == ("q_recycle",)


def test_transfer_clock_must_match_its_source() -> None:
    """A held draw cannot be declared as a stage transfer, nor a stage outlet as interval-start."""
    with pytest.raises(ValueError, match="integration_stage but its source holds an interval-start sample"):
        _recycle_plant(TransferTiming.INTEGRATION_STAGE).compile()


def test_fitted_equipment_values_build_qualified_parameter_space() -> None:
    """Collect fitted leaves by equipment instance and strip declarations when compiling."""
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    mixer = Mixer(PortSpec(schema, Phase.LIQUID), ("left", "right"), PrescribedContext(101325.0))
    equipment = tuple(
        Equipment(
            name,
            mixer,
            FittedParams(
                Fitted(
                    0.6,
                    bounds=(0.3, 0.9),
                    scale=0.2,
                    group="hydraulics",
                    unit="dimensionless",
                    source="datasheet p. 4",
                ),
                roughness=0.01,
            ),
            finite_only_policy(),
        )
        for name in ("drain_a", "drain_b")
    )
    plant = Plant(
        equipment,
        (Transfer(EquipmentPort("drain_a", "out"), EquipmentPort("drain_b", "left")),),
        {
            "feed_a": Inlet(EquipmentPort("drain_a", "left")),
            "feed_b": Inlet(EquipmentPort("drain_a", "right")),
            "feed_c": Inlet(EquipmentPort("drain_b", "right")),
        },
        {"product": EquipmentPort("drain_b", "out")},
    )

    space = plant.parameter_space()
    encoded = space.encode(space.template)
    decoded = space.decode(space.template, encoded)

    assert space.names == ("drain_a.cd", "drain_b.cd")
    assert tuple(coordinate.path for coordinate in space.coordinates) == (
        ".nodes['drain_a'].cd",
        ".nodes['drain_b'].cd",
    )
    assert (space.coordinates[0].scale, space.coordinates[0].group) == (0.2, "hydraulics")
    assert (space.coordinates[0].unit, space.coordinates[0].source) == (
        "dimensionless",
        "datasheet p. 4",
    )
    assert all(
        bool(jnp.array_equal(left, right))
        for left, right in zip(jax.tree_util.tree_leaves(decoded), jax.tree_util.tree_leaves(space.template), strict=True)
    )
    compiled = plant.compile()
    assert compiled.nodes["drain_a"].params.cd == 0.6
    assert compiled.nodes["drain_b"].params.cd == 0.6
    assert compiled.nodes["drain_a"].params.roughness == 0.01


def test_fitted_rejects_unknown_unit_labels() -> None:
    """Reject fit metadata whose unit is absent from the engineering registry."""
    with pytest.raises(ValueError, match="unknown unit"):
        Fitted(0.6, bounds=(0.3, 0.9), unit="furlongs")


def test_fitted_rejects_initial_value_outside_bounds() -> None:
    """Require the initial value to be admissible for its fit bounds."""
    with pytest.raises(ValueError, match="within ordered bounds"):
        Fitted(1.0, bounds=(0.3, 0.9))


def test_measurement_must_reference_declared_equipment() -> None:
    """A state reference names equipment the plant declares."""
    schema = ComponentSchema(
        names=("tracer",), particulate=(False,), tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),),
    )
    mixer = Mixer(PortSpec(schema, Phase.LIQUID), ("left", "right"), PrescribedContext(101325.0))
    level = Measurement("LT", ScaleReference(StateReference("tank", "m3", ("volume_m3",)), 0.5, "m"), "m", 0.0, 1.0)

    with pytest.raises(ValueError, match="unknown equipment 'tank'"):
        Plant((Equipment("M", mixer, None, finite_only_policy()),), (), {}, {}, (level,))


def test_measurement_bounds_come_in_pairs() -> None:
    with pytest.raises(ValueError, match="both low and high"):
        Measurement("LT", StateReference("M", "m3", ("volume_m3",)), "m", low=0.0)
