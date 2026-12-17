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
from process_control_benchmarks.equalization_tank import make_equalization_environment


def test_catalog_tracks_configured_equalization_units_and_declarations() -> None:
    """Every configured node contributes its live ports, params, and module citation declaration."""
    flowsheet = make_equalization_environment().model.flowsheet

    catalog = catalog_units(flowsheet)

    assert {unit.name for unit in catalog} == set(flowsheet.nodes)
    tank = query_catalog(catalog, "tank")
    assert {port.name for port in tank.ports} == {"inlet", "outlet", "overflow"}
    assert {parameter.name for parameter in tank.parameters} == {"v_min_m3", "geometry", "weir", "capacity_m3"}
    assert {parameter.valid_range for parameter in tank.parameters} == {"undeclared"}
    capacity = next(parameter for parameter in tank.parameters if parameter.name == "capacity_m3")
    assert capacity.value == 300.0
    assert tank.citation_exception
    assert json.loads(render_catalog_json(catalog))[0]["name"] == catalog[0].name
    assert "# Process-control unit catalog" in render_catalog_markdown(catalog)


def test_catalog_discovers_unit_and_plant_model_types_from_the_package() -> None:
    """Known unit and plant declarations remain discoverable without a registry."""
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
    assert "BSM1Totalizer" in render_unit_type_catalog_markdown(declarations)
    assert json.loads(render_unit_type_catalog_json(declarations))[0]["implementation"] == declarations[0].implementation
