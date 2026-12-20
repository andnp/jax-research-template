from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from process_control.components import ComponentSchema
from process_control.fields import StreamField
from process_control.flowsheet import FlowsheetReport, Port
from process_control.streams import Stream
from process_control.unit_registry import validate_unit


def inlet_flow_reference(name: str = "influent") -> StreamReference:
    return StreamReference(StreamLocation.INLET, name, StreamField.FLOW)


def outlet_flow_reference(name: str) -> StreamReference:
    return StreamReference(StreamLocation.OUTLET, name, StreamField.FLOW)


def inlet_component_reference(name: str, component: str | int) -> StreamReference:
    return StreamReference(StreamLocation.INLET, name, StreamField.COMPONENTS, component)


def outlet_component_reference(name: str, component: str | int) -> StreamReference:
    return StreamReference(StreamLocation.OUTLET, name, StreamField.COMPONENTS, component)


def port_flow_reference(port: Port) -> StreamReference:
    return StreamReference(StreamLocation.FLOWSHEET_PORT, port, StreamField.FLOW)


def port_component_reference(port: Port, component: str | int) -> StreamReference:
    return StreamReference(StreamLocation.FLOWSHEET_PORT, port, StreamField.COMPONENTS, component)


def total_solids_reference(location: StreamLocation, key: str | Port, schema: ComponentSchema) -> TotalSolidsReference:
    return TotalSolidsReference(StreamReference(location, key, StreamField.COMPONENTS), schema)


def input_signal_reference(signal: str, scale: float = 1.0) -> SignalReference:
    return SignalReference(signal, scale)


@dataclass(frozen=True)
class IntervalIntegral:
    """Expose one accepted flowsheet ledger quadrature as an interval sensor."""

    ledger: str
    rate: str


@runtime_checkable
class MeasurementReference(Protocol):
    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array: ...


@runtime_checkable
class UnitBearingReference(Protocol):
    unit: str


@dataclass(frozen=True)
class SignalReference:
    signal: str
    scale: float = 1.0

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[self.signal] * self.scale


@dataclass(frozen=True)
class ActuatorOutput:
    """The output of the actuator driving a `<equipment>.<port>` signal, which a delivery delay can hold apart from it."""

    signal: str
    scale: float = 1.0

    @property
    def key(self) -> str:
        return f"actuator.{self.signal}.output"

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[self.key] * self.scale


@dataclass(frozen=True)
class ConstantReference:
    value: float
    unit: str

    def __post_init__(self) -> None:
        validate_unit(self.unit)

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs, report
        return jnp.asarray(self.value)


@dataclass(frozen=True)
class StateReference:
    equipment: str
    unit: str | tuple[str, ...] | None
    path: tuple[str | int, ...] = ()

    def __post_init__(self) -> None:
        if self.unit is not None:
            validate_unit(self.unit)

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        value = plant[self.equipment]
        for keys, leaf in jax.tree_util.tree_flatten_with_path(value)[0]:
            if len(keys) == len(self.path) and all(_state_key_matches(key, part) for key, part in zip(keys, self.path, strict=True)):
                return jnp.asarray(leaf)
        raise KeyError(f"equipment {self.equipment!r} has no state field path {self.path!r}")


def _state_key_matches(key: object, part: str | int) -> bool:
    if isinstance(key, jax.tree_util.DictKey):
        return key.key == part
    if isinstance(key, jax.tree_util.GetAttrKey):
        return key.name == part
    if isinstance(key, jax.tree_util.SequenceKey):
        return key.idx == part
    return False


@dataclass(frozen=True)
class DiagnosticReference:
    equipment: str
    diagnostic: str
    unit: str

    def __post_init__(self) -> None:
        validate_unit(self.unit)

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.diagnostics[(self.equipment, self.diagnostic)]


class StreamLocation(Enum):
    INLET = "inlet"
    OUTLET = "outlet"
    FLOWSHEET_PORT = "flowsheet_port"


@dataclass(frozen=True)
class StreamReference:
    location: StreamLocation
    key: str | Port
    field: StreamField
    component: str | int | None = None

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inputs
        if self.location is StreamLocation.INLET:
            if not isinstance(self.key, str):
                raise TypeError("inlet stream references require a string key")
            stream = inlets[self.key]
        elif self.location is StreamLocation.OUTLET:
            if not isinstance(self.key, str):
                raise TypeError("external outlet references require a string key")
            stream = report.outlets[self.key]
        else:
            if not isinstance(self.key, Port):
                raise TypeError("flowsheet stream references require a Port key")
            stream = report.streams[self.key]
        if not isinstance(stream, Stream):
            raise TypeError(f"measurement source {self.key!r} is not a Stream")
        match self.field:
            case StreamField.FLOW:
                if self.component is not None:
                    raise ValueError("component selectors require the components stream field")
                return stream.flow
            case StreamField.COMPONENTS:
                if self.component is not None:
                    index = stream.schema.index(self.component) if isinstance(self.component, str) else self.component
                    return stream.components[index]
                return stream.components
            case StreamField.TEMPERATURE:
                return stream.temperature_k
            case StreamField.PRESSURE:
                return stream.pressure_pa


@dataclass(frozen=True)
class ScaleReference:
    source: MeasurementReference
    scale: float
    output_unit: str
    offset: float = 0.0

    def __post_init__(self) -> None:
        validate_unit(self.output_unit)

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        return self.source.resolve(plant, inlets, inputs, report) * self.scale + self.offset


@dataclass(frozen=True)
class RatioReference:
    numerator: MeasurementReference
    denominator: MeasurementReference

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        numerator = self.numerator.resolve(plant, inlets, inputs, report)
        denominator = self.denominator.resolve(plant, inlets, inputs, report)
        return numerator / jnp.where(denominator != 0.0, denominator, jnp.nan)


@dataclass(frozen=True)
class IndexReference:
    source: MeasurementReference
    index: int

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        return self.source.resolve(plant, inlets, inputs, report)[self.index]


@dataclass(frozen=True)
class TotalSolidsReference:
    source: MeasurementReference
    schema: ComponentSchema

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        return self.schema.tss(self.source.resolve(plant, inlets, inputs, report))


@dataclass(frozen=True)
class SumReference:
    terms: tuple[MeasurementReference, ...]

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        return sum((term.resolve(plant, inlets, inputs, report) for term in self.terms), jnp.zeros(()))


@dataclass(frozen=True)
class TupleReference:
    values: tuple[MeasurementReference, ...]

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        return jnp.stack(tuple(value.resolve(plant, inlets, inputs, report) for value in self.values))
