import json

from process_control.catalog import (
    catalog_unit_types,
    catalog_units,
    query_catalog,
    query_unit_type,
    render_catalog_json,
    render_catalog_markdown,
    render_unit_type_catalog_json,
    render_unit_type_catalog_markdown,
)
from process_control.catalog_guidance import CatalogParameterGuidance
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import Phase, PortSpec, PrescribedContext
from process_control.flowsheet import Mixer, Splitter
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import VariableHoldup
from process_control_benchmarks.equalization_tank import make_equalization_environment
from process_control_benchmarks.h2s_scrubber.environment import make_h2s_scrubber_environment


def test_catalog_tracks_configured_equalization_units_and_declarations() -> None:
    """Every configured node contributes its live ports, params, and module citation declaration."""
    flowsheet = make_equalization_environment().model.flowsheet

    catalog = catalog_units(flowsheet)

    assert {unit.name for unit in catalog} == set(flowsheet.nodes)
    tank = query_catalog(catalog, "tank")
    assert {port.name for port in tank.ports} == {"inlet", "outlet", "overflow"}
    assert {parameter.name for parameter in tank.parameters} == {"v_min_m3", "geometry", "weir", "capacity_m3", "release_fraction"}
    assert {parameter.valid_range for parameter in tank.parameters} == {"undeclared"}
    capacity = next(parameter for parameter in tank.parameters if parameter.name == "capacity_m3")
    assert capacity.value == 300.0
    assert tank.citation_exception
    assert json.loads(render_catalog_json(catalog))[0]["name"] == catalog[0].name
    assert "# Process-control unit catalog" in render_catalog_markdown(catalog)


def test_catalog_discovers_unit_and_plant_model_types_from_the_package() -> None:
    """An author can choose a fixed source or configured mixer before building a flowsheet."""
    declarations = catalog_unit_types()
    implementations = {item.implementation for item in declarations}
    assert {
        "process_control.units.holdup.VariableHoldup",
        "process_control.units.h2s_scrubber.plant.ScrubberPlantUnit",
        "process_control.plants.bsm1_totalizer.BSM1Totalizer",
        "process_control.flowsheet.Mixer",
        "process_control.flowsheet.Splitter",
    } <= implementations
    totalizer = next(item for item in declarations if item.implementation.endswith("BSM1Totalizer"))
    assert query_unit_type(declarations, "BSM1Totalizer") == totalizer
    assert totalizer.inlet_ports_from == "instance.inlet_ports"
    assert totalizer.parameters_from == "configured node.params"
    feed_source = query_unit_type(declarations, "FeedSource")
    assert feed_source.purpose is not None
    assert feed_source.guidance is not None
    assert feed_source.guidance.required_connections == "Declare `flow` and `components` as equipment input signals."
    assert feed_source.guidance.port_configuration == "No inlet ports; the fixed liquid outlet is `out`, with components and bases from `schema`."
    mixer = query_unit_type(declarations, "Mixer")
    assert mixer.purpose is not None
    assert mixer.guidance is not None
    assert mixer.guidance.required_connections == "Connect a source to every configured inlet name and supply the context temperature signal."
    assert mixer.guidance.port_configuration == "One liquid inlet per name in `inlets`; the liquid outlet is always `out`."
    splitter = query_unit_type(declarations, "Splitter")
    assert splitter.guidance is not None
    assert splitter.guidance.required_connections == "Connect one source to `in` and supply one draw command for every configured draw name."
    assert splitter.guidance.port_configuration == "The liquid inlet is always `in`; liquid outlets are the names in `draws` plus the configured `remainder` name."
    for name in ("Mixer", "Splitter", "ScrubberPlantUnit"):
        assert query_unit_type(declarations, name).implementation.endswith(f".{name}")
    holdup = query_unit_type(declarations, "VariableHoldup")
    assert holdup.guidance is not None
    parameters = {parameter.path: parameter for parameter in holdup.guidance.parameters}
    assert parameters["v_min_m3"].unit == "m3"
    assert parameters["v_min_m3"].physical_domain is not None
    assert parameters["v_min_m3"].physical_domain.describe("v_min_m3") == "0 <= v_min_m3 < +∞"
    assert parameters["release_fraction"].unit == "dimensionless"
    assert parameters["release_fraction"].physical_domain is not None
    assert parameters["release_fraction"].physical_domain.describe("release_fraction") == "0 <= release_fraction < +∞"
    assert parameters["release_fraction"].equipment_operating_limits is None
    assert parameters["release_fraction"].study_search_bounds is None
    assert CatalogParameterGuidance(
        "legacy_parameter", "unknown quantity", None, None, "No source declares its domain.", "No unit is declared."
    ).unit is None

    serialized = json.loads(render_unit_type_catalog_json(declarations))
    by_name = {item["implementation"].rsplit(".", 1)[-1]: item for item in serialized}
    assert by_name["FeedSource"]["guidance"]["example"] == feed_source.guidance.example
    assert by_name["Mixer"]["guidance"]["port_configuration"] == mixer.guidance.port_configuration
    assert by_name["Splitter"]["guidance"]["example_outlet_ports"] == list(splitter.guidance.example_outlet_ports)
    assert by_name["VariableHoldup"]["guidance"]["parameters"][1]["unit"] == "dimensionless"
    markdown = render_unit_type_catalog_markdown(declarations)
    assert f"## {feed_source.implementation}" in markdown
    assert f"Purpose: {feed_source.purpose}" in markdown
    assert f"Valid example: `{mixer.guidance.example}`" in markdown
    assert f"Port configuration: {splitter.guidance.port_configuration}" in markdown
    assert "| release_fraction | relative draw-interlock release margin | dimensionless |" in markdown
    assert json.loads(render_unit_type_catalog_json(declarations))[0]["implementation"] == declarations[0].implementation

    schema = ComponentSchema(
        ("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.SPECIES, "conservative tracer"),)
    )
    namespace = {
        "SCHEMA": schema,
        "FeedSource": FeedSource,
        "Mixer": Mixer,
        "Splitter": Splitter,
        "VariableHoldup": VariableHoldup,
        "PortSpec": PortSpec,
        "Phase": Phase,
        "PrescribedContext": PrescribedContext,
    }
    examples = ((feed_source, FeedSource), (mixer, Mixer), (splitter, Splitter), (holdup, VariableHoldup))
    for declaration, expected_type in examples:
        assert declaration.guidance is not None
        instance = eval(declaration.guidance.example, namespace)
        assert isinstance(instance, expected_type)
        inlet_names, outlet_names = _port_names(instance)
        assert inlet_names == declaration.guidance.example_inlet_ports
        assert outlet_names == declaration.guidance.example_outlet_ports


def test_h2s_catalog_roundtrips_nested_parameters_as_json_values() -> None:
    """H₂S configuration leaves remain numeric and JSON-native after catalog rendering.

    Nested dataclass and named-tuple fields must remain addressable by dotted paths.
    """
    environment = make_h2s_scrubber_environment()
    config = environment.config
    flowsheet = environment.model.flowsheet
    catalog = json.loads(render_catalog_json(catalog_units(flowsheet)))
    scrubber = next(item for item in catalog if item["name"] == "scrubber")
    parameters = {item["name"]: item["value"] for item in scrubber["parameters"]}

    assert parameters["sump.weir.crest_m"] == config.sump.overflow_crest_m
    assert parameters["makeup_position_knots"] == list(config.makeup.position_knots_pct)
    assert parameters["liquid.caustic_mass_fraction"] == config.liquid.caustic_mass_fraction


def _port_names(unit: object) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not isinstance(unit, FeedSource | Mixer | Splitter | VariableHoldup):
        raise AssertionError(f"catalog example constructed unexpected type {type(unit).__name__}")
    return tuple(unit.inlet_ports), tuple(unit.outlet_ports)
