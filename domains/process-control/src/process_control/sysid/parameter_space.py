"""Named bounded coordinates mapped to scalar leaves of a parameter pytree."""

from dataclasses import dataclass, field
from difflib import get_close_matches
from hashlib import sha256
from json import dumps
from math import isfinite
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, slots=True)
class ParameterCoordinate:
    """One scalar leaf, its search bounds, and optional scale, group, unit and source."""

    name: str
    path: str
    lower: float
    upper: float
    scale: float = 1.0
    group: str | None = None
    unit: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.path:
            raise ValueError("parameter name and pytree path must not be empty")
        if not all(isfinite(value) for value in (self.lower, self.upper)) or self.lower > self.upper:
            raise ValueError("parameter bounds must be finite and ordered")
        if not isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("parameter scale must be finite and positive")
        if self.group == "":
            raise ValueError("parameter group must not be empty")


@dataclass(frozen=True, slots=True, init=False)
class ParameterSpace:
    """Ordered coordinates over scalar leaves of a parameter tree; its template gives the initial vector."""

    coordinates: tuple[ParameterCoordinate, ...]
    template: object = field(compare=False, hash=False)

    def __init__(self, coordinates: tuple[ParameterCoordinate, ...], template: object) -> None:
        if not coordinates:
            raise ValueError("at least one parameter coordinate is required")
        names = tuple(item.name for item in coordinates)
        paths = tuple(item.path for item in coordinates)
        if len(set(names)) != len(names) or len(set(paths)) != len(paths):
            raise ValueError("parameter names and pytree paths must be non-empty and unique")
        _validate_paths(template, coordinates)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "template", template)
        initial = np.asarray(self.encode(template), dtype=np.float64)
        lower = np.asarray([item.lower for item in coordinates], dtype=np.float64)
        upper = np.asarray([item.upper for item in coordinates], dtype=np.float64)
        outside = [
            item.name for item, value, low, high in zip(coordinates, initial, lower, upper, strict=True)
            if not low <= value <= high
        ]
        if outside:
            raise ValueError(f"initial values outside their declared bounds: {outside}")

    @property
    def names(self) -> tuple[str, ...]:
        """Return coordinate names in vector order."""
        return tuple(item.name for item in self.coordinates)

    @property
    def digest(self) -> str:
        """Identify the ordered coordinate schema independently of its template values."""
        payload = [{"name": item.name, "path": item.path, "unit": item.unit} for item in self.coordinates]
        return sha256(dumps(payload, separators=(",", ":")).encode()).hexdigest()

    @property
    def groups(self) -> tuple[str, ...]:
        """Return distinct coordinate groups in declaration order."""
        return tuple(dict.fromkeys(item.group for item in self.coordinates if item.group is not None))

    @property
    def bounds(self) -> tuple[jax.Array, jax.Array]:
        """Return lower and upper bounds in coordinate order."""
        return (
            jnp.asarray([item.lower for item in self.coordinates]),
            jnp.asarray([item.upper for item in self.coordinates]),
        )

    @property
    def scales(self) -> jax.Array:
        """Return normalization scales in coordinate order."""
        return jnp.asarray([item.scale for item in self.coordinates])

    def indices_for_groups(self, groups: tuple[str, ...]) -> jax.Array:
        """Return vector indices for selected groups in declaration order."""
        selected = set(groups)
        unknown = selected.difference(self.groups)
        if unknown:
            raise ValueError(f"unknown parameter groups: {sorted(unknown)}")
        return jnp.asarray(
            [index for index, item in enumerate(self.coordinates) if item.group in selected],
            dtype=jnp.int32,
        )

    def encode(self, params: object) -> jax.Array:
        """Extract the selected scalar leaves from a parameter pytree."""
        _validate_paths(params, self.coordinates)
        leaves = leaves_by_path(params)
        values = [jnp.asarray(leaves[item.path]) for item in self.coordinates]
        if any(value.shape != () for value in values):
            raise ValueError("search coordinates must select scalar parameter leaves")
        return jnp.stack(values)

    def decode[T](self, params: T, values: jax.Array) -> T:
        """Replace selected scalar leaves while preserving the parameter structure."""
        _validate_paths(params, self.coordinates)
        if values.shape != (len(self.coordinates),):
            raise ValueError("parameter vector must match the coordinate count")
        replacements = dict(zip((item.path for item in self.coordinates), values, strict=True))

        def replace_leaf(path: tuple[object, ...], leaf: object) -> object:
            key = jax.tree_util.keystr(path)
            if key not in replacements:
                return leaf
            return jnp.asarray(replacements[key], dtype=jnp.asarray(leaf).dtype)

        return jax.tree_util.tree_map_with_path(replace_leaf, params)


def leaves_by_path(params: object) -> dict[str, Any]:
    """Map each pytree leaf's keystr path, the form coordinates use, to its value."""
    return {jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)}


def _validate_paths(params: object, coordinates: tuple[ParameterCoordinate, ...]) -> None:
    valid_paths = tuple(leaves_by_path(params))
    missing = [coordinate.path for coordinate in coordinates if coordinate.path not in valid_paths]
    if not missing:
        return
    messages = []
    for path in missing:
        nearest = get_close_matches(path, valid_paths, n=1, cutoff=0.0)
        suggestion = f"; nearest valid path is {nearest[0]!r}" if nearest else ""
        messages.append(f"{path!r}{suggestion}")
    raise ValueError(f"parameter paths not found in template: {', '.join(messages)}")
