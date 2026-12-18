"""Named bounded coordinates mapped to leaves of a ``Params`` pytree."""

from dataclasses import dataclass
from difflib import get_close_matches
from math import isfinite

import jax
import jax.numpy as jnp

from process_control.model import Params


@dataclass(frozen=True, slots=True)
class ParameterCoordinate:
    """One scalar Params leaf and its search bounds."""

    name: str
    path: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not self.name or not self.path:
            raise ValueError("parameter name and pytree path must not be empty")
        if not all(isfinite(value) for value in (self.lower, self.upper)) or self.lower > self.upper:
            raise ValueError("parameter bounds must be finite and ordered")


@dataclass(frozen=True, slots=True, init=False)
class ParameterSpace:
    """Ordered calibration coordinates over selected ``Params`` leaves."""

    coordinates: tuple[ParameterCoordinate, ...]

    def __init__(self, coordinates: tuple[ParameterCoordinate, ...], params: Params) -> None:
        names = tuple(item.name for item in coordinates)
        paths = tuple(item.path for item in coordinates)
        if not names or len(set(names)) != len(names) or len(set(paths)) != len(paths):
            raise ValueError("parameter names and pytree paths must be non-empty and unique")
        _validate_paths(params, coordinates)
        object.__setattr__(self, "coordinates", coordinates)

    @property
    def bounds(self) -> tuple[jax.Array, jax.Array]:
        """Return lower and upper bounds in coordinate order."""
        return (
            jnp.asarray([item.lower for item in self.coordinates]),
            jnp.asarray([item.upper for item in self.coordinates]),
        )

    def encode(self, params: Params) -> jax.Array:
        """Extract the selected scalar leaves from a Params pytree."""
        _validate_paths(params, self.coordinates)
        leaves = {jax.tree_util.keystr(path): value for path, value in jax.tree_util.tree_leaves_with_path(params)}
        values = [jnp.asarray(leaves[item.path]) for item in self.coordinates]
        if any(value.shape != () for value in values):
            raise ValueError("search coordinates must select scalar Params leaves")
        return jnp.stack(values)

    def decode(self, params: Params, values: jax.Array) -> Params:
        """Replace selected scalar leaves while preserving the Params structure."""
        _validate_paths(params, self.coordinates)
        if values.shape != (len(self.coordinates),):
            raise ValueError("parameter vector must match the coordinate count")
        replacements = dict(zip((item.path for item in self.coordinates), values, strict=True))

        def replace_leaf(path: tuple[object, ...], leaf: object) -> object:
            key = jax.tree_util.keystr(path)
            if key not in replacements:
                return leaf
            return jnp.asarray(replacements[key], dtype=jnp.asarray(leaf).dtype)

        result = jax.tree_util.tree_map_with_path(replace_leaf, params)
        return result


def _validate_paths(params: Params, coordinates: tuple[ParameterCoordinate, ...]) -> None:
    valid_paths = tuple(
        jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(params)
    )
    missing = [coordinate.path for coordinate in coordinates if coordinate.path not in valid_paths]
    if not missing:
        return
    messages = []
    for path in missing:
        nearest = get_close_matches(path, valid_paths, n=1, cutoff=0.0)
        suggestion = f"; nearest valid path is {nearest[0]!r}" if nearest else ""
        messages.append(f"{path!r}{suggestion}")
    raise ValueError(f"parameter paths not found in Params: {', '.join(messages)}")
