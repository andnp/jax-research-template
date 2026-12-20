"""Portable fitted values tied to an ordered ParameterSpace identity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from json import dumps, loads
from math import isfinite
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from process_control.sysid.parameter_space import ParameterSpace


@dataclass(frozen=True, slots=True)
class FrozenFit:
    names: tuple[str, ...]
    values: tuple[float, ...]
    space_digest: str

    def __post_init__(self) -> None:
        if not self.names or len(self.names) != len(self.values) or len(set(self.names)) != len(self.names):
            raise ValueError("frozen fit needs one unique name per value")
        if not self.space_digest or not all(isfinite(value) for value in self.values):
            raise ValueError("frozen fit needs finite values and a space digest")

    @classmethod
    def from_vector(cls, space: ParameterSpace, values: jax.Array) -> FrozenFit:
        physical_values = np.asarray(values, dtype=np.float64)
        if physical_values.shape != (len(space.coordinates),):
            raise ValueError("fitted vector must match the parameter space coordinate count")
        for coordinate, value in zip(space.coordinates, physical_values, strict=True):
            if not coordinate.lower <= value <= coordinate.upper:
                raise ValueError(f"fitted value for {coordinate.name!r} is outside its declared bounds")
        return cls(space.names, tuple(float(value) for value in physical_values), space.digest)

    def values_for(self, space: ParameterSpace) -> jax.Array:
        if self.space_digest != space.digest or self.names != space.names:
            raise ValueError("frozen fit does not match the parameter space")
        for coordinate, value in zip(space.coordinates, self.values, strict=True):
            if not coordinate.lower <= value <= coordinate.upper:
                raise ValueError(f"fitted value for {coordinate.name!r} is outside its declared bounds")
        return jnp.asarray(self.values)

    def apply[T](self, space: ParameterSpace, template: T) -> T:
        return space.decode(template, self.values_for(space))

    def to_json(self) -> str:
        return dumps(asdict(self), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, source: str) -> FrozenFit:
        payload: object = loads(source)
        if not isinstance(payload, dict):
            raise ValueError("frozen fit JSON must contain an object")
        names = payload.get("names")
        values = payload.get("values")
        space_digest = payload.get("space_digest")
        if (
            not isinstance(names, list)
            or not all(isinstance(name, str) for name in names)
            or not isinstance(values, list)
            or not all(isinstance(value, (int, float)) for value in values)
            or not isinstance(space_digest, str)
        ):
            raise ValueError("frozen fit JSON has invalid names, values or space_digest")
        return cls(tuple(names), tuple(float(value) for value in values), space_digest)

    def save(self, path: Path) -> None:
        path.write_text(self.to_json())

    @classmethod
    def load(cls, path: Path) -> FrozenFit:
        return cls.from_json(path.read_text())
