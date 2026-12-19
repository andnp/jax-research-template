"""Machine-readable catalog for configured units in a flowsheet."""

import importlib
import inspect
import json
import pkgutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from types import ModuleType
from typing import Protocol, runtime_checkable

import jax
import numpy as np

from process_control import flowsheet as flowsheet_module
from process_control import plants, units
from process_control.catalog_guidance import UnitGuidance
from process_control.flowsheet import Flowsheet


@dataclass(frozen=True, slots=True)
class CatalogParameter:
    name: str
    value: object
    valid_range: str


@dataclass(frozen=True, slots=True)
class CatalogPort:
    name: str
    direction: str
    phase: str
    components: tuple[str, ...]
    bases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CatalogUnit:
    name: str
    implementation: str
    ports: tuple[CatalogPort, ...]
    parameters: tuple[CatalogParameter, ...]
    citations: tuple[dict[str, object], ...]
    citation_exception: str | None


@dataclass(frozen=True, slots=True)
class CatalogUnitType:
    implementation: str
    purpose: str | None
    guidance: UnitGuidance | None
    inlet_ports_from: str
    outlet_ports_from: str
    parameters_from: str
    citations: tuple[dict[str, object], ...]
    citation_exception: str | None


def catalog_unit_types() -> tuple[CatalogUnitType, ...]:
    """Discover flowsheet primitives, units, and unit-like plant models."""
    entries = []
    modules: list[ModuleType] = [flowsheet_module]
    for package in (units, plants):
        for module_info in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            modules.append(importlib.import_module(module_info.name))
    for module in modules:
        for _, candidate in inspect.getmembers(module, inspect.isclass):
            protocol_marker = inspect.getattr_static(candidate, "_is_protocol", False)
            if candidate.__module__ != module.__name__ or protocol_marker is True:
                continue
            if not _is_unit_type(candidate):
                continue
            declarations = vars(module)
            citations = tuple(asdict(item) for item in declarations.get("CITATIONS", ()))
            entries.append(
                CatalogUnitType(
                    f"{candidate.__module__}.{candidate.__qualname__}",
                    inspect.getdoc(candidate),
                    _unit_guidance(candidate),
                    "instance.inlet_ports",
                    "instance.outlet_ports",
                    "configured node.params",
                    citations,
                    declarations.get("CITATION_EXCEPTION"),
                )
            )
    return tuple(sorted(entries, key=lambda item: item.implementation))


def query_unit_type(units: tuple[CatalogUnitType, ...], name: str) -> CatalogUnitType:
    """Return one discovered unit type by its full name or unambiguous class name."""
    matches = tuple(
        unit
        for unit in units
        if unit.implementation == name or unit.implementation.endswith(f".{name}")
    )
    if len(matches) != 1:
        raise KeyError(f"catalog has {len(matches)} unit types named {name!r}")
    return matches[0]


def catalog_units(flowsheet: Flowsheet) -> tuple[CatalogUnit, ...]:
    """Describe every configured unit in a flowsheet from its live declarations."""
    entries = []
    for name, node in sorted(flowsheet.nodes.items()):
        unit = node.unit
        module = importlib.import_module(type(unit).__module__)
        declarations = vars(module)
        citations = tuple(asdict(item) for item in declarations.get("CITATIONS", ()))
        params = () if node.params is None else _parameters(node.params)
        ports = tuple(
            CatalogPort(port, "inlet", spec.phase.value, spec.schema.names, tuple(str(base) for base in spec.schema.bases))
            for port, spec in sorted(unit.inlet_ports.items())
        ) + tuple(
            CatalogPort(port, "outlet", spec.phase.value, spec.schema.names, tuple(str(base) for base in spec.schema.bases))
            for port, spec in sorted(unit.outlet_ports.items())
        )
        entries.append(
            CatalogUnit(
                name,
                f"{type(unit).__module__}.{type(unit).__qualname__}",
                ports,
                params,
                citations,
                declarations.get("CITATION_EXCEPTION"),
            )
        )
    return tuple(entries)


def query_catalog(units: tuple[CatalogUnit, ...], name: str) -> CatalogUnit:
    """Return the configured unit with the requested flowsheet node name."""
    for unit in units:
        if unit.name == name:
            return unit
    raise KeyError(f"catalog has no unit named {name!r}; available units are {[unit.name for unit in units]}")


def render_catalog_json(units: tuple[CatalogUnit, ...]) -> str:
    """Render stable machine-readable JSON."""
    return json.dumps([asdict(unit) for unit in units], indent=2, sort_keys=True, default=str) + "\n"


def render_unit_type_catalog_json(units: tuple[CatalogUnitType, ...]) -> str:
    """Render the discovered unit library and its declaration sources as stable JSON."""
    return json.dumps([asdict(unit) for unit in units], indent=2, sort_keys=True) + "\n"


def render_catalog_markdown(units: tuple[CatalogUnit, ...]) -> str:
    """Render configured units, ports, parameters, and source citations as Markdown."""
    lines = ["# Process-control unit catalog", ""]
    for unit in units:
        lines.extend(
            (
                f"## {unit.name} ({unit.implementation})",
                "",
                "### Ports",
                "",
                "| Direction | Port | Phase | Components | Bases |",
                "|---|---|---|---|---|",
            )
        )
        lines.extend(
            f"| {port.direction} | {port.name} | {port.phase} | {', '.join(port.components)} | {', '.join(port.bases)} |"
            for port in unit.ports
        )
        lines.extend(("", "### Parameters", "", "| Name | Configured value | Valid range |", "|---|---|---|"))
        lines.extend(f"| {item.name} | {item.value} | {item.valid_range} |" for item in unit.parameters)
        lines.extend(("", "### Citations", ""))
        lines.extend(f"- {item}" for item in unit.citations)
        if unit.citation_exception:
            lines.append(f"- Citation exception: {unit.citation_exception}")
        if not unit.citations and not unit.citation_exception:
            lines.append("- Citation declaration: undeclared in the implementation module")
        lines.append("")
    return "\n".join(lines)


def render_unit_type_catalog_markdown(units: tuple[CatalogUnitType, ...]) -> str:
    """Render pre-instantiation guidance for discovered unit types."""
    lines = ["# Process-control unit type catalog", ""]
    for unit in units:
        lines.extend(
            (
                f"## {unit.implementation}",
                "",
                f"- Purpose: {unit.purpose or 'Undeclared'}",
                f"- Required connections: {unit.guidance.required_connections if unit.guidance else 'Undeclared'}",
                f"- Port configuration: {unit.guidance.port_configuration if unit.guidance else 'Undeclared'}",
                f"- Valid example: `{unit.guidance.example if unit.guidance else 'Undeclared'}`",
                f"- Inlet declarations: `{unit.inlet_ports_from}`",
                f"- Outlet declarations: `{unit.outlet_ports_from}`",
                f"- Parameters: `{unit.parameters_from}`",
                "- Configured values: joined after instantiation; physical domains, operating limits, and study bounds are separate.",
            )
        )
        if unit.guidance and unit.guidance.parameters:
            lines.extend(
                (
                    "",
                    "| Parameter | Quantity | Unit | Physical domain | Domain basis | Equipment limits | Study bounds |",
                    "|---|---|---|---|---|---|---|",
                )
            )
            lines.extend(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    parameter.path,
                    parameter.quantity,
                    parameter.unit or "Undeclared",
                    parameter.physical_domain.describe(parameter.path) if parameter.physical_domain else "Unknown",
                    parameter.physical_domain_reason,
                    parameter.equipment_operating_limits or "Not declared",
                    parameter.study_search_bounds or "Not declared",
                )
                for parameter in unit.guidance.parameters
            )
        lines.extend(f"- Citation: {citation}" for citation in unit.citations)
        if unit.citation_exception:
            lines.append(f"- Citation exception: {unit.citation_exception}")
        if not unit.citations and not unit.citation_exception:
            lines.append("- Citation declaration: undeclared in the implementation module")
        lines.append("")
    return "\n".join(lines)


def _unit_guidance(candidate: type[object]) -> UnitGuidance | None:
    value = inspect.getattr_static(candidate, "CATALOG", None)
    return value if isinstance(value, UnitGuidance) else None


def _parameters(params: object, prefix: str = "") -> tuple[CatalogParameter, ...]:
    if is_dataclass(params) and not isinstance(params, type):
        params = asdict(params)
    elif isinstance(params, tuple) and isinstance(params, _NamedTupleLike):
        params = params._asdict()
    if isinstance(params, Mapping):
        return tuple(
            parameter
            for name, child in params.items()
            for parameter in _parameters(child, f"{prefix}.{name}" if prefix else str(name))
        )
    return (CatalogParameter(prefix or "value", _catalog_value(params), "undeclared"),)


@runtime_checkable
class _NamedTupleLike(Protocol):
    def _asdict(self) -> Mapping[str, object]: ...


def _catalog_value(value: object) -> object:
    if isinstance(value, jax.Array | np.ndarray):
        return np.asarray(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _is_unit_type(candidate: type[object]) -> bool:
    required = (
        "inlet_ports",
        "outlet_ports",
        "evaluation_groups",
        "input_ports",
        "stateful",
        "evaluate_group",
        "derivatives",
        "project",
    )
    return all(inspect.getattr_static(candidate, name, None) is not None for name in required)
