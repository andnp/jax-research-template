from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np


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


def _validate_name(name: str, label: str) -> None:
    if not name or name.strip() != name:
        raise ValueError(f"{label} name must be non-empty and trimmed, got {name!r}")
