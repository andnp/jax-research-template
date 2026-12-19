"""Contracts for the saved evidence that binds an assumption table to its inputs and revision."""

import jax.numpy as jnp
import pytest
from process_control.assumptions import (
    Assumption,
    AssumptionEvidence,
    AssumptionTable,
    EvidenceKind,
    build_assumption_evidence,
    build_assumption_table,
)
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace

GAIN = ".nodes['tank_a']['gain']"
RAMP = ".instruments['pump']['ramp_rate']"


def _plant() -> Params:
    return Params(
        nodes={"tank_a": {"gain": jnp.array(1.0)}, "tank_b": {"gain": jnp.array(2.0)}},
        instruments={"pump": {"ramp_rate": jnp.array(0.5)}},
    )


def _assumption(decision: str = "sizing of the tank") -> Assumption:
    return Assumption(
        path=GAIN,
        unit="dimensionless",
        evidence=EvidenceKind.MEASURED,
        source="synthetic commissioning log",
        reason="measured at commissioning",
        varies=True,
        decision_if_wrong=decision,
        range_basis="synthetic bounds",
    )


def _table(assumption: Assumption | None = None) -> AssumptionTable:
    space = ParameterSpace((ParameterCoordinate("gain_a", GAIN, 0.0, 4.0),), _plant())
    fixed = Assumption(
        path=RAMP,
        unit="h-1",
        evidence=EvidenceKind.DATASHEET,
        source="synthetic datasheet",
        reason="pump catalogue",
        varies=False,
        decision_if_wrong="ramp time of the feed pump",
    )
    return build_assumption_table((assumption or _assumption(), fixed), _plant(), space)


def _evidence(
    table: AssumptionTable,
    *,
    inputs: dict[str, bytes] | None = None,
    git_sha: str = "abc123",
) -> AssumptionEvidence:
    return build_assumption_evidence(
        table,
        inputs=inputs or {"historian": b"synthetic historian bytes"},
        git_sha=git_sha,
        timing_convention="steady-state values over the whole run",
    )


def test_evidence_hash_is_stable_for_identical_inputs() -> None:
    """Rebuilding from the same table, inputs and revision reproduces the saved hash."""
    first = _evidence(_table())
    second = _evidence(_table())

    assert first.provenance.data_sha256 == second.provenance.data_sha256


def test_changing_an_input_changes_the_evidence_hash() -> None:
    """A different historian file is a different experiment, so the hash must move."""
    baseline = _evidence(_table())
    changed = _evidence(_table(), inputs={"historian": b"edited historian bytes"})

    assert baseline.provenance.data_sha256 != changed.provenance.data_sha256


def test_changing_an_assumption_changes_the_evidence_hash() -> None:
    """Revising the decision an assumption would change must be visible in the saved evidence."""
    baseline = _evidence(_table())
    changed = _evidence(_table(_assumption(decision="sizing of the caustic dosing pump")))

    assert baseline.provenance.data_sha256 != changed.provenance.data_sha256


def test_evidence_records_revision_fitted_order_and_split() -> None:
    """The provenance names the revision, fitted coordinate order and fixed/fitted split."""
    evidence = _evidence(_table())
    decisions = {item.name: item.reason for item in evidence.provenance.decisions}

    assert evidence.provenance.git_sha == "abc123"
    assert decisions["fitted-coordinate-order"] == GAIN
    assert decisions["fixed-fitted-split"] == "1 fitted, 1 fixed"
    assert decisions[f"assumption:{RAMP}"] == "ramp time of the feed pump"


def test_evidence_refuses_a_table_with_unresolved_rows() -> None:
    """A table with a non-scalar or undeclared row cannot be saved as evidence."""
    space = ParameterSpace((ParameterCoordinate("gain_a", GAIN, 0.0, 4.0),), _plant())
    undeclared = build_assumption_table((), _plant(), space)

    with pytest.raises(ValueError, match="unresolved") as error:
        _evidence(undeclared)
    assert GAIN in str(error.value)


def test_evidence_requires_a_revision() -> None:
    """An evidence record without a revision is refused by the provenance layer."""
    with pytest.raises(ValueError, match="git_sha"):
        _evidence(_table(), git_sha="")


def test_evidence_keeps_the_table_it_was_built_from() -> None:
    """Binding evidence leaves the rows it is built from untouched."""
    table = _table()
    evidence = _evidence(table)

    assert evidence.table == table
