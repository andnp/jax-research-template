"""Declarations that compile an equipment graph into the process-control kernel."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from process_control.flowsheet import Flowsheet, Node, Port, RhsEvaluation, build_flowsheet
from process_control.instrumentation import PassthroughInstrument, SensorInstrument
from process_control.integration_policy import IntegrationPolicy
from process_control.ledger import LedgerSpec
from process_control.measurements import MeasurementReference, ScaleReference, StateReference
from process_control.model import Params
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.unit_registry import unit_definition
from process_control.units.contract import ContinuousUnit


@dataclass(frozen=True)
class EquipmentPort:
    equipment: str
    port: str

    def __post_init__(self) -> None:
        if not self.equipment or not self.port:
            raise ValueError("equipment and port names must not be empty")


@dataclass(frozen=True)
class Action:
    name: str
    unit: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("action name must not be empty")
        unit_definition(self.unit)


class TransferTiming(Enum):
    INTEGRATION_STAGE = "integration_stage"
    INTERVAL_START = "interval_start"


@runtime_checkable
class HeldOutlets(Protocol):
    """Equipment whose named outlets hold an interval-start sample, mapped to the input port carrying it."""

    @property
    def held_outlets(self) -> Mapping[str, str]: ...

    def sample(self, state: object, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: object) -> Mapping[str, jax.Array]: ...


@dataclass(frozen=True)
class Transfer:
    source: EquipmentPort
    target: EquipmentPort
    timing: TransferTiming = TransferTiming.INTEGRATION_STAGE


@dataclass(frozen=True)
class Measurement:
    """A typed reading of the plant through an instrument; observed readings need [low, high] to bind."""

    name: str
    reference: MeasurementReference
    unit: str
    low: float | None = None
    high: float | None = None
    instrument: SensorInstrument = field(default_factory=PassthroughInstrument)
    params: object = None
    observed: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("measurement name must not be empty")
        unit_definition(self.unit)
        _check_bounds(f"measurement {self.name!r}", self.low, self.high)


@dataclass(frozen=True)
class Fitted:
    """A parameter's initial value and calibration metadata at its equipment declaration."""

    value: float
    bounds: tuple[float, float]
    scale: float = 1.0
    group: str | None = None
    unit: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.value) or len(self.bounds) != 2 or not all(isfinite(bound) for bound in self.bounds):
            raise ValueError("fitted value and bounds must be finite")
        if self.bounds[0] > self.bounds[1] or not self.bounds[0] <= self.value <= self.bounds[1]:
            raise ValueError("fitted value must lie within ordered bounds")
        if not isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("fitted scale must be finite and positive")
        if self.group == "" or self.source == "":
            raise ValueError("fitted group and source must not be empty")
        if self.unit is not None:
            unit_definition(self.unit)

    def coordinate(self, name: str, path: str) -> ParameterCoordinate:
        return ParameterCoordinate(
            name=name,
            path=path,
            lower=self.bounds[0],
            upper=self.bounds[1],
            scale=self.scale,
            group=self.group,
            unit=self.unit,
            source=self.source,
        )


@dataclass(frozen=True)
class Equipment:
    name: str
    unit: ContinuousUnit
    params: object
    policy: IntegrationPolicy
    actions: Mapping[str, Action] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("equipment name must not be empty")
        for port, action in self.actions.items():
            if not port or not isinstance(action, Action):
                raise ValueError("equipment actions must map non-empty ports to Action declarations")


@dataclass(frozen=True)
class Plant:
    equipment: tuple[Equipment, ...]
    transfers: tuple[Transfer, ...]
    inlets: Mapping[str, EquipmentPort]
    outlets: Mapping[str, EquipmentPort]
    measurements: tuple[Measurement, ...] = ()
    ledgers: tuple[LedgerSpec[Mapping[str, object], RhsEvaluation], ...] = ()

    def __post_init__(self) -> None:
        names = tuple(item.name for item in self.equipment)
        if not names or len(set(names)) != len(names):
            raise ValueError("plant equipment names must be non-empty and unique")
        measurement_names = tuple(item.name for item in self.measurements)
        if len(measurement_names) != len(set(measurement_names)):
            raise ValueError("measurement names must be unique")
        known = set(names)
        for measurement in self.measurements:
            reference = measurement.reference
            while isinstance(reference, ScaleReference):
                reference = reference.source
            if isinstance(reference, StateReference) and reference.equipment not in known:
                raise ValueError(f"measurement {measurement.name!r} refers to unknown equipment {reference.equipment!r}")

    def compile(self) -> Flowsheet:
        held = {item.name: _held_outlets(item.unit) for item in self.equipment}
        for transfer in self.transfers:
            source = transfer.source
            sampled = source.port in held.get(source.equipment, {})
            if sampled != (transfer.timing is TransferTiming.INTERVAL_START):
                clock = "holds an interval-start sample" if sampled else "is resolved at integration stages"
                raise ValueError(
                    f"transfer {source.equipment}.{source.port} -> {transfer.target.equipment}.{transfer.target.port} "
                    f"is declared {transfer.timing.value} but its source {clock}"
                )
        nodes = {
            item.name: Node(
                item.unit,
                _initial_values(item.params),
                inputs={port: action.name for port, action in item.actions.items()},
                policy=item.policy,
                step_sampler=item.unit if isinstance(item.unit, HeldOutlets) and held[item.name] else None,
                sampled_inputs=tuple(held[item.name].values()),
            )
            for item in self.equipment
        }
        connections = tuple(
            (Port(transfer.source.equipment, transfer.source.port), Port(transfer.target.equipment, transfer.target.port))
            for transfer in self.transfers
        )
        return build_flowsheet(
            nodes,
            connections,
            {name: Port(target.equipment, target.port) for name, target in self.inlets.items()},
            {name: Port(source.equipment, source.port) for name, source in self.outlets.items()},
            self.ledgers,
        )

    def parameter_space(self) -> ParameterSpace:
        source = Params(nodes={item.name: item.params for item in self.equipment}, instruments={})
        template = Params(nodes={item.name: _initial_values(item.params) for item in self.equipment}, instruments={})
        coordinates = tuple(
            leaf.coordinate(_parameter_name(path), jax.tree_util.keystr(path))
            for path, leaf in jax.tree_util.tree_leaves_with_path(source)
            if isinstance(leaf, Fitted)
        )
        if not coordinates:
            raise ValueError("plant declares no fitted equipment parameters")
        return ParameterSpace(coordinates, template)


def _check_bounds(label: str, low: float | None, high: float | None) -> None:
    if (low is None) != (high is None):
        raise ValueError(f"{label} needs both low and high, or neither")
    if low is not None and high is not None and not (isfinite(low) and isfinite(high) and low <= high):
        raise ValueError(f"{label} bounds must be finite with low <= high")


def _held_outlets(unit: ContinuousUnit) -> Mapping[str, str]:
    return unit.held_outlets if isinstance(unit, HeldOutlets) else {}


def _initial_values(params: object) -> object:
    def initial_value(value: object) -> object:
        return value.value if isinstance(value, Fitted) else value

    return jax.tree_util.tree_map(initial_value, params)


def _parameter_name(path: tuple[object, ...]) -> str:
    parts = tuple(_path_part(key) for key in path)
    if len(parts) < 2 or parts[0] != "nodes" or not isinstance(parts[1], str):
        raise ValueError(f"fitted parameter path is not equipment-scoped: {jax.tree_util.keystr(path)}")
    equipment = parts[1]
    local_path = parts[2:]
    local_name = ".".join(str(part) for part in local_path)
    return f"{equipment}.{local_name}" if local_name else equipment


def _path_part(key: object) -> str | int:
    if isinstance(key, jax.tree_util.DictKey):
        if isinstance(key.key, (str, int)):
            return key.key
    elif isinstance(key, jax.tree_util.GetAttrKey):
        return key.name
    elif isinstance(key, jax.tree_util.SequenceKey):
        return key.idx
    raise TypeError(f"unsupported fitted parameter path key: {key!r}")


def convert_unit(value: float | jax.Array, source: str, target: str) -> jax.Array:
    source_definition = unit_definition(source)
    target_definition = unit_definition(target)
    if source == target:
        return jnp.asarray(value)
    if source_definition.dimension != target_definition.dimension:
        raise ValueError(f"cannot convert {source!r} ({source_definition.dimension}) to {target!r} ({target_definition.dimension})")
    si_value = jnp.asarray(value) * source_definition.scale + source_definition.offset
    return (si_value - target_definition.offset) / target_definition.scale
