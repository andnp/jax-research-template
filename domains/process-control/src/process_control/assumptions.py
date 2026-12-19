"""Host-side record of what each configured parameter value rests on and what would change if it were wrong."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from difflib import get_close_matches
from enum import StrEnum
from hashlib import sha256
from typing import Any

import jax.numpy as jnp

from process_control.provenance import Decision, Provenance, make_provenance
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


@dataclass(frozen=True, slots=True)
class AssumptionEvidence:
    """A clean assumption table bound to its input hashes, timing convention and revision."""

    timing_convention: str
    inputs: tuple[tuple[str, str], ...]
    table: AssumptionTable
    provenance: Provenance


def build_assumption_evidence(
    table: AssumptionTable,
    *,
    inputs: Mapping[str, bytes],
    git_sha: str,
    timing_convention: str,
) -> AssumptionEvidence:
    """Bind a table with no problem rows to input hashes, revision and named decisions."""
    if table.problems:
        raise ValueError(f"assumption table has unresolved rows: {', '.join(row.path for row in table.problems)}")
    input_hashes = tuple((name, sha256(data).hexdigest()) for name, data in sorted(inputs.items()))
    body = _evidence_body(dict(input_hashes), timing_convention, table)
    decisions = [
        Decision("conversion-basis", "values stay in their declared registry unit; no conversion is applied"),
        Decision("timing-convention", timing_convention),
        Decision("fitted-coordinate-order", ", ".join(row.path for row in table.fitted)),
        Decision(
            "fixed-fitted-split",
            f"{len(table.fitted)} fitted, {len(table.rows) - len(table.fitted)} fixed",
        ),
    ]
    for row in table.rows:
        if row.assumption is not None:
            decisions.append(Decision(f"assumption:{row.path}", row.assumption.decision_if_wrong))
    provenance = make_provenance(_canonical_bytes(body), ("process-control",), git_sha, tuple(decisions))
    return AssumptionEvidence(timing_convention, input_hashes, table, provenance)


def _row_record(row: AssumptionRow) -> dict[str, Any]:
    return {
        "path": row.path,
        "status": row.status.value,
        "value": row.value,
        "detail": row.detail,
        "assumption": None if row.assumption is None else asdict(row.assumption),
        "coordinate": None if row.coordinate is None else asdict(row.coordinate),
    }


def _evidence_body(inputs: Mapping[str, str], timing_convention: str, table: AssumptionTable) -> dict[str, Any]:
    return {
        "inputs": dict(inputs),
        "timing_convention": timing_convention,
        "table": [_row_record(row) for row in table.rows],
    }


def _canonical_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def to_json(evidence: AssumptionEvidence) -> str:
    """Serialize evidence as JSON that `from_json` reads back to an equal record."""
    body = _evidence_body(dict(evidence.inputs), evidence.timing_convention, evidence.table)
    provenance = evidence.provenance
    document = {
        **body,
        "provenance": {
            "data_sha256": provenance.data_sha256,
            "package_versions": [list(item) for item in provenance.package_versions],
            "git_sha": provenance.git_sha,
            "decisions": [{"name": item.name, "reason": item.reason} for item in provenance.decisions],
        },
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def from_json(text: str) -> AssumptionEvidence:
    """Read evidence back, refusing content whose recomputed hash differs from the saved one."""
    document = json.loads(text)
    table = AssumptionTable(tuple(_row_from_record(record) for record in document["table"]))
    inputs = tuple(sorted((name, digest) for name, digest in document["inputs"].items()))
    saved = document["provenance"]
    provenance = Provenance(
        data_sha256=saved["data_sha256"],
        package_versions=tuple((name, version) for name, version in saved["package_versions"]),
        git_sha=saved["git_sha"],
        decisions=tuple(Decision(item["name"], item["reason"]) for item in saved["decisions"]),
    )
    body = _evidence_body(dict(inputs), document["timing_convention"], table)
    if sha256(_canonical_bytes(body)).hexdigest() != provenance.data_sha256:
        raise ValueError("evidence hash does not match its contents")
    return AssumptionEvidence(document["timing_convention"], inputs, table, provenance)


def _row_from_record(record: dict[str, Any]) -> AssumptionRow:
    assumption = None
    if record["assumption"] is not None:
        fields = dict(record["assumption"])
        fields["evidence"] = EvidenceKind(fields["evidence"])
        fields["depends_on"] = tuple(fields["depends_on"])
        assumption = Assumption(**fields)
    coordinate = None if record["coordinate"] is None else ParameterCoordinate(**record["coordinate"])
    return AssumptionRow(
        record["path"],
        RowStatus(record["status"]),
        assumption,
        coordinate,
        record["value"],
        record["detail"],
    )


def to_markdown(evidence: AssumptionEvidence) -> str:
    """Render evidence as Markdown tables built from the same rows and provenance as the JSON."""
    table = evidence.table
    provenance = evidence.provenance
    packages = ", ".join(f"{name} {version}" for name, version in provenance.package_versions)
    lines = [
        "# Assumption evidence",
        "",
        f"- Timing convention: {_cell(evidence.timing_convention)}",
        f"- Revision: `{provenance.git_sha}`",
        f"- Evidence SHA-256: `{provenance.data_sha256}`",
        f"- Packages: {_cell(packages)}",
        "",
        "## Fitted coordinates",
        "",
        "| # | Name | Path | Value | Lower | Upper | Unit | Evidence | Range basis | Source |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for index, row in enumerate(table.fitted):
        coordinate = _required(row.coordinate, row.path)
        item = _declared(row)
        lines.append(
            _line(
                index,
                coordinate.name,
                row.path,
                row.value,
                coordinate.lower,
                coordinate.upper,
                coordinate.unit or "",
                item.evidence,
                item.range_basis or "",
                item.source,
            )
        )
    lines += [
        "",
        "## Fixed inputs",
        "",
        "| Path | Value | Unit | Evidence | Varies | Depends on | Source | Reason | Decision if wrong |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in table.rows:
        if row.coordinate is None:
            item = _declared(row)
            depends = ", ".join(item.depends_on)
            lines.append(
                _line(
                    row.path,
                    row.value,
                    item.unit,
                    item.evidence,
                    item.varies,
                    depends,
                    item.source,
                    item.reason,
                    item.decision_if_wrong,
                )
            )
    lines += ["", "## Decisions", ""]
    lines += [f"- `{item.name}`: {_cell(item.reason)}" for item in provenance.decisions]
    lines += ["", "## Inputs", ""]
    lines += [f"- `{name}`: `{digest}`" for name, digest in evidence.inputs]
    return "\n".join(lines) + "\n"


def _declared(row: AssumptionRow) -> Assumption:
    return _required(row.assumption, row.path)


def _required[T](value: T | None, path: str) -> T:
    if value is None:
        raise ValueError(f"row {path!r} has no declared assumption")
    return value


def _line(*cells: object) -> str:
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
