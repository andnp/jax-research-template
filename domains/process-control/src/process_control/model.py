from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Protocol

import jax
import numpy as np

from process_control._jax_dataclass import jax_dataclass
from process_control.flowsheet import Flowsheet
from process_control.integration_records import IntegrationContext


@dataclass(frozen=True)
class FieldSpec:
    shape: tuple[int, ...]
    unit: str | tuple[str, ...]
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]

    def __post_init__(self) -> None:
        low = np.broadcast_to(np.asarray(self.low), self.shape)
        high = np.broadcast_to(np.asarray(self.high), self.shape)
        if np.any(~np.isfinite(low)) or np.any(~np.isfinite(high)) or np.any(low > high):
            raise ValueError("spec bounds must be finite and satisfy low <= high elementwise")
        if isinstance(self.unit, tuple) and len(self.unit) != (self.shape[0] if self.shape else 1):
            raise ValueError("component units must match the leading field dimension")


@dataclass(frozen=True)
class ActionSpec:
    name: str
    shape: tuple[int, ...]
    unit: str
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]
    target: str

    def __post_init__(self) -> None:
        _validate_name(self.name, "action")
        FieldSpec(self.shape, self.unit, self.low, self.high)
        _validate_name(self.target, "action target")


@dataclass(frozen=True)
class ExogenousSpec:
    name: str
    target: str
    shape: tuple[int, ...] | None = None
    unit: str | None = None
    low: float | tuple[float, ...] | None = None
    high: float | tuple[float, ...] | None = None
    fields: Mapping[str, FieldSpec] | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name, "exogenous")
        _validate_name(self.target, "exogenous target")
        is_signal = self.shape is not None or self.unit is not None or self.low is not None or self.high is not None
        if is_signal == (self.fields is not None):
            raise ValueError("exogenous spec must declare either signal fields or stream fields")
        if is_signal:
            if self.shape is None or self.unit is None or self.low is None or self.high is None:
                raise ValueError("signal exogenous specs need shape, unit, low, and high")
            FieldSpec(self.shape, self.unit, self.low, self.high)
        elif set(self.fields or {}) != {"flow", "components", "temperature_k", "pressure_pa"}:
            raise ValueError("stream exogenous fields must be flow, components, temperature_k, and pressure_pa")


@dataclass(frozen=True)
class SensorSpec:
    name: str
    shape: tuple[int, ...]
    unit: str
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        _validate_name(self.name, "sensor")
        FieldSpec(self.shape, self.unit, self.low, self.high)
        _validate_name(self.source, "sensor source")


@dataclass(frozen=True)
class Interface:
    actions: tuple[ActionSpec, ...]
    exogenous: tuple[ExogenousSpec, ...]
    sensors: tuple[SensorSpec, ...]

    def __post_init__(self) -> None:
        for label, specs in (("action", self.actions), ("exogenous", self.exogenous), ("sensor", self.sensors)):
            names = tuple(spec.name for spec in specs)
            if len(set(names)) != len(names):
                raise ValueError(f"{label} names must be unique, got {names}")


@jax_dataclass
class Params:
    nodes: dict[str, object]
    instruments: dict[str, object]


@jax_dataclass
class _RuntimeState:
    plant: Mapping[str, object]
    context: IntegrationContext
    sensor_states: dict[str, object]
    actuator_states: dict[str, object]
    controller_states: dict[str, object]
    sensors: dict[str, jax.Array]
    step_count: jax.Array


@jax_dataclass
class Handle:
    _state: _RuntimeState
    _last_good: _RuntimeState


@jax_dataclass
class StepStatus:
    integration_status: jax.Array
    reason: jax.Array
    event_index: jax.Array
    completed_time_h: jax.Array
    retries: jax.Array
    segments: jax.Array
    location_iterations: jax.Array
    transitions: jax.Array
    plant_valid: jax.Array
    rhs_valid: jax.Array
    sensors_valid: jax.Array
    exogenous_valid: jax.Array
    held_last_good: jax.Array


@dataclass(frozen=True)
class InspectionValue:
    value: object
    unit: str | None


class Model(Protocol):
    specs: Interface

    def default_params(self): ...

    def init(self, key: jax.Array, params: Params, exogenous: Mapping[str, object]) -> tuple[Handle, dict[str, jax.Array], StepStatus]: ...

    def step(
        self,
        handle: Handle,
        action: Mapping[str, jax.Array],
        exogenous: Mapping[str, object],
        key: jax.Array,
        params: Params,
    ) -> tuple[Handle, dict[str, jax.Array], StepStatus]: ...

    def inspect(self, handle: Handle) -> Mapping[str, InspectionValue]: ...


def _parameterized_flowsheet(flowsheet: Flowsheet, params: Params):
    if set(params.nodes) != set(flowsheet.nodes):
        raise ValueError(f"node params must be exactly {sorted(flowsheet.nodes)}, got {sorted(params.nodes)}")
    nodes = {name: replace(node, params=params.nodes[name]) for name, node in flowsheet.nodes.items()}
    return replace(flowsheet, nodes=nodes)


def _validate_name(name: str, label: str) -> None:
    if not name or name.strip() != name:
        raise ValueError(f"{label} name must be non-empty and trimmed, got {name!r}")
