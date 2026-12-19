"""Machine-readable catalog for configured units in a flowsheet."""

import importlib
import inspect
import json
import pkgutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from math import isfinite
from numbers import Real
from types import ModuleType
from typing import Protocol, runtime_checkable

import jax
import numpy as np

from process_control import flowsheet as flowsheet_module
from process_control import plants, units
from process_control.catalog_guidance import CatalogParameterGuidance, ParameterInterval, UnitGuidance
from process_control.flowsheet import Flowsheet
from process_control.unit_registry import validate_unit


@dataclass(frozen=True, slots=True)
class CatalogParameter:
    name: str
    value: object
    quantity: str | None
    unit: str | None
    unit_reason: str | None
    physical_domain: ParameterInterval | None
    physical_domain_reason: str | None
    equipment_operating_limits: ParameterInterval | None
    study_search_bounds: ParameterInterval | None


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
            guidance = _unit_guidance(candidate)
            if guidance is not None:
                _validate_parameter_guidance(candidate.__qualname__, guidance.parameters)
            entries.append(
                CatalogUnitType(
                    f"{candidate.__module__}.{candidate.__qualname__}",
                    inspect.getdoc(candidate),
                    guidance,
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
        guidance = _unit_guidance(type(unit))
        params = _catalog_parameters(name, node.params, guidance)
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
        lines.extend(
            (
                "",
                "### Parameters",
                "",
                "| Name | Configured value | Quantity | Unit | Unit note | Physical domain | Domain basis | Equipment limits | Study bounds |",
                "|---|---|---|---|---|---|---|---|---|",
            )
        )
        lines.extend(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                item.name,
                item.value,
                item.quantity or "Undeclared",
                item.unit or "Undeclared",
                item.unit_reason or "",
                item.physical_domain.describe(item.name) if item.physical_domain else "Unknown",
                item.physical_domain_reason or "No type-level declaration",
                item.equipment_operating_limits.describe(item.name) if item.equipment_operating_limits else "Not declared",
                item.study_search_bounds.describe(item.name) if item.study_search_bounds else "Not declared",
            )
            for item in unit.parameters
        )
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
                    parameter.equipment_operating_limits.describe(parameter.path) if parameter.equipment_operating_limits else "Not declared",
                    parameter.study_search_bounds.describe(parameter.path) if parameter.study_search_bounds else "Not declared",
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
    if value is None:
        return None
    if not isinstance(value, UnitGuidance):
        raise TypeError(f"{candidate.__qualname__}.CATALOG must be UnitGuidance; replace the untyped declaration.")
    return value


def _validate_parameter_guidance(node: str, parameters: tuple[CatalogParameterGuidance, ...]) -> None:
    seen: set[str] = set()
    for parameter in parameters:
        if parameter.path in seen:
            raise ValueError(f"{node}.{parameter.path}: duplicate catalog parameter declaration; keep one entry.")
        seen.add(parameter.path)
        for label, interval in (
            ("physical domain", parameter.physical_domain),
            ("equipment operating limits", parameter.equipment_operating_limits),
            ("study search bounds", parameter.study_search_bounds),
        ):
            if interval is not None:
                problem = interval.validation_error()
                if problem:
                    raise ValueError(f"{node}.{parameter.path}: invalid {label}: {problem}; correct the CATALOG interval.")


def _catalog_parameters(
    node: str, params: object, guidance: UnitGuidance | None
) -> tuple[CatalogParameter, ...]:
    parameter_values = _parameter_values(params)
    declared = () if guidance is None else guidance.parameters
    _validate_parameter_guidance(node, declared)
    values_by_path: dict[str, object] = {}
    for path, value in parameter_values:
        if path in values_by_path:
            raise ValueError(f"{node}.{path}: duplicate configured parameter path; disambiguate the parameter tree.")
        values_by_path[path] = value
    declarations_by_path = {parameter.path: parameter for parameter in declared}
    for path in declarations_by_path.keys() - values_by_path.keys():
        raise ValueError(f"{node}.{path}: stale catalog parameter path; update or remove the CATALOG declaration.")
    return tuple(
        _catalog_parameter(node, path, value, declarations_by_path.get(path))
        for path, value in parameter_values
    )


def _catalog_parameter(
    node: str, path: str, value: object, guidance: CatalogParameterGuidance | None
) -> CatalogParameter:
    if guidance is not None:
        if guidance.unit is not None:
            validate_unit(guidance.unit)
        domain = guidance.physical_domain
        if domain is not None:
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
                raise ValueError(
                    f"{node}.{path}: physical-domain validation needs a finite numeric value; correct the configured parameter."
                )
            numeric = float(value)
            if not domain.contains(numeric):
                raise ValueError(
                    f"{node}.{path}: value {value!r} is outside physical domain {domain.describe(path)}; adjust the value or correct CATALOG."
                )
        return CatalogParameter(
            path,
            value,
            guidance.quantity,
            guidance.unit,
            guidance.unit_reason,
            guidance.physical_domain,
            guidance.physical_domain_reason,
            guidance.equipment_operating_limits,
            guidance.study_search_bounds,
        )
    return CatalogParameter(path, value, None, None, "No type-level unit declaration", None, None, None, None)


def _parameter_values(params: object, prefix: str = "") -> tuple[tuple[str, object], ...]:
    if params is None:
        return () if not prefix else ((prefix, None),)
    if is_dataclass(params) and not isinstance(params, type):
        params = asdict(params)
    elif isinstance(params, tuple) and isinstance(params, _NamedTupleLike):
        params = params._asdict()
    if isinstance(params, Mapping):
        return tuple(
            value
            for name, child in params.items()
            for value in _parameter_values(child, f"{prefix}.{name}" if prefix else str(name))
        )
    return ((prefix or "value", _catalog_value(params)),)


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
