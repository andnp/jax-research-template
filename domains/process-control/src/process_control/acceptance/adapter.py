"""Build adapter types for the acceptance suite; oracles never import a build (ADR 008 section 1).

No published source: implements ADR 008.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, NamedTuple, Protocol

import jax
import numpy as np

from process_control.unit_registry import validate_unit

PyTree = Any
type Exogenous = Mapping[str, jax.Array | Mapping[str, jax.Array]]


@dataclass(frozen=True, slots=True)
class Coordinate:
    """One named parameter with its admissible range and the source that justifies it."""

    path: str
    value: float
    unit: str
    low: float
    high: float
    source: str


@dataclass(frozen=True, slots=True)
class ParameterVector:
    """Flat parameter array whose entries are named by coordinates."""

    values: jax.Array
    coordinates: tuple[Coordinate, ...]

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.coordinates),):
            raise ValueError(
                f"values shape {self.values.shape} does not match {len(self.coordinates)} coordinates"
            )
        paths = [coordinate.path for coordinate in self.coordinates]
        if len(set(paths)) != len(paths):
            raise ValueError("coordinate paths must be unique")
        for coordinate in self.coordinates:
            validate_unit(coordinate.unit)

    def digest(self) -> str:
        """SHA-256 over each coordinate's path, unit and value, in vector order."""
        hasher = sha256()
        values = np.asarray(self.values, dtype=np.float64)
        for coordinate, value in zip(self.coordinates, values, strict=True):
            hasher.update(f"{coordinate.path}\0{coordinate.unit}\0".encode())
            hasher.update(value.tobytes())
        return hasher.hexdigest()


class Step(NamedTuple):
    """One interval's outcome: state, boundary sensors, integrated transfers and validity flags."""

    state: PyTree
    sensors: Mapping[str, jax.Array]
    transfers: Mapping[str, jax.Array]
    status: Mapping[str, jax.Array]


class Build[ExogenousT](Protocol):
    """Adapter that exposes an initial state and one compiled transition."""

    @property
    def sensor_units(self) -> Mapping[str, str]: ...

    @property
    def transfer_units(self) -> Mapping[str, str]: ...

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> PyTree: ...

    def compile(self, params: jax.Array) -> Callable[
        [PyTree, Mapping[str, jax.Array], ExogenousT, jax.Array], Step
    ]:
        """Return transition(state, action, exogenous, key) -> Step, safe under jax.jit and jax.vmap."""

    def inventories(self, state: PyTree) -> Mapping[str, jax.Array]:
        """Inventory per declared scope and basis, e.g. "T101.water" in m3."""

    def sensors(self, state: PyTree) -> Mapping[str, jax.Array]:
        """Read every declared sensor at a boundary without advancing."""
