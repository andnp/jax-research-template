"""Host-side record of what each configured parameter value rests on and what would change if it were wrong."""

from dataclasses import dataclass
from difflib import get_close_matches
from enum import StrEnum
from typing import Any

import jax.numpy as jnp

from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace, leaves_by_path
from process_control.unit_registry import validate_unit


class EvidenceKind(StrEnum):
    """How a configured value was obtained."""

    MEASURED = "measured"
    DATASHEET = "datasheet"
    FITTED = "fitted"
    ASSUMED = "assumed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Assumption:
    """One configured parameter path with its evidence and the decision it would change."""

    path: str
    unit: str
    evidence: EvidenceKind
    source: str
    reason: str
    varies: bool
    decision_if_wrong: str
    range_basis: str | None = None
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("assumption path must not be empty")
        try:
            validate_unit(self.unit)
        except ValueError as error:
            raise ValueError(f"assumption {self.path!r}: {error}") from error
        for label, text in (
            ("source", self.source),
            ("reason", self.reason),
            ("decision_if_wrong", self.decision_if_wrong),
        ):
            if not text.strip():
                raise ValueError(f"assumption {self.path!r} needs a non-empty {label}")
        uncertain = self.varies or self.evidence in (EvidenceKind.ASSUMED, EvidenceKind.UNKNOWN)
        if uncertain and not (self.range_basis or "").strip():
            raise ValueError(f"assumption {self.path!r} is uncertain and needs a range_basis")
        if self.path in self.depends_on:
            raise ValueError(f"assumption {self.path!r} cannot depend on itself")


class RowStatus(StrEnum):
    """How one configured path resolved against the parameter tree and the fit space."""

    FIXED = "fixed"
    FITTED = "fitted"
    UNDECLARED = "undeclared"
    AMBIGUOUS = "ambiguous"
    NON_SCALAR = "non_scalar"
    STATIC = "static"


_CLEAN = frozenset({RowStatus.FIXED, RowStatus.FITTED})


@dataclass(frozen=True, slots=True)
class AssumptionRow:
    """One resolved parameter path; `value` is the tree's scalar value when it has one."""

    path: str
    status: RowStatus
    assumption: Assumption | None
    coordinate: ParameterCoordinate | None
    value: float | None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class AssumptionTable:
    """Fitted coordinate rows in coordinate order, followed by fixed assumption rows."""

    rows: tuple[AssumptionRow, ...]

    @property
    def fitted(self) -> tuple[AssumptionRow, ...]:
        """Return the rows for fitted coordinates in coordinate order."""
        return tuple(row for row in self.rows if row.coordinate is not None)

    @property
    def problems(self) -> tuple[AssumptionRow, ...]:
        """Return rows that are not cleanly fixed or fitted."""
        return tuple(row for row in self.rows if row.status not in _CLEAN)


def build_assumption_table(
    assumptions: tuple[Assumption, ...],
    params: object,
    space: ParameterSpace,
) -> AssumptionTable:
    """Join declared assumptions to a parameter tree and fit space; a path matching no leaf raises."""
    leaves = leaves_by_path(params)
    declared: dict[str, Assumption] = {}
    for item in assumptions:
        if item.path in declared:
            raise ValueError(f"duplicate assumption for {item.path!r}")
        declared[item.path] = item
    for item in assumptions:
        for dependency in item.depends_on:
            if dependency not in leaves:
                raise _unknown_path(dependency, leaves)
    fitted_paths = {coordinate.path for coordinate in space.coordinates}
    fitted = tuple(
        _fitted_row(coordinate, declared.get(coordinate.path), leaves) for coordinate in space.coordinates
    )
    fixed = tuple(_fixed_row(item, leaves) for item in assumptions if item.path not in fitted_paths)
    return AssumptionTable(fitted + fixed)


def _fitted_row(
    coordinate: ParameterCoordinate,
    item: Assumption | None,
    leaves: dict[str, Any],
) -> AssumptionRow:
    value = float(jnp.asarray(leaves[coordinate.path]))
    if item is None:
        return AssumptionRow(coordinate.path, RowStatus.UNDECLARED, None, coordinate, value, "no assumption declared")
    if not item.varies:
        return AssumptionRow(coordinate.path, RowStatus.STATIC, item, coordinate, value, "declared static but fitted")
    return AssumptionRow(coordinate.path, RowStatus.FITTED, item, coordinate, value)


def _fixed_row(item: Assumption, leaves: dict[str, Any]) -> AssumptionRow:
    if item.path not in leaves:
        matches = tuple(key for key in leaves if key.startswith(item.path) and key[len(item.path)] in ".[")
        if not matches:
            raise _unknown_path(item.path, leaves)
        detail = f"selects {len(matches)} leaves: {', '.join(matches)}"
        return AssumptionRow(item.path, RowStatus.AMBIGUOUS, item, None, None, detail)
    shape = jnp.asarray(leaves[item.path]).shape
    if shape != ():
        return AssumptionRow(item.path, RowStatus.NON_SCALAR, item, None, None, f"leaf shape {shape}")
    value = float(jnp.asarray(leaves[item.path]))
    return AssumptionRow(item.path, RowStatus.FIXED, item, None, value)


def _unknown_path(path: str, leaves: dict[str, Any]) -> ValueError:
    nearest = get_close_matches(path, tuple(leaves), n=1, cutoff=0.0)
    suggestion = f"; nearest valid path is {nearest[0]!r}" if nearest else ""
    return ValueError(f"parameter path {path!r} matches no leaf in the parameter tree{suggestion}")
