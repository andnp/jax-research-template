"""Contracts for the JSON and Markdown renderings of assumption evidence."""

import json

import jax.numpy as jnp
import pytest
from process_control.assumptions import (
    Assumption,
    AssumptionEvidence,
    EvidenceKind,
    build_assumption_evidence,
    build_assumption_table,
    from_json,
    to_json,
    to_markdown,
)
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace

GAIN_A = ".nodes['tank_a']['gain']"
GAIN_B = ".nodes['tank_b']['gain']"
PUMP_RAMP = ".instruments['pump']['ramp_rate']"


def _plant() -> Params:
    return Params(
        nodes={"tank_a": {"gain": jnp.array(1.0)}, "tank_b": {"gain": jnp.array(2.0)}},
        instruments={"pump": {"ramp_rate": jnp.array(0.5)}},
    )


def _evidence() -> AssumptionEvidence:
    fitted = Assumption(
        path=GAIN_B,
        unit="dimensionless",
        evidence=EvidenceKind.ASSUMED,
        source="synthetic sizing sheet",
        reason="tank B outflow coefficient",
        varies=True,
        decision_if_wrong="sizing | mixing of tank B",
        range_basis="synthetic bounds",
    )
    fixed = Assumption(
        path=GAIN_A,
        unit="dimensionless",
        evidence=EvidenceKind.MEASURED,
        source="synthetic commissioning log",
        reason="measured at commissioning",
        varies=False,
        decision_if_wrong="tank A level control",
        depends_on=(GAIN_B,),
    )
    pump = Assumption(
        path=PUMP_RAMP,
        unit="h-1",
        evidence=EvidenceKind.DATASHEET,
        source="synthetic pump datasheet",
        reason="catalogue ramp rate",
        varies=False,
        decision_if_wrong="feed ramp time",
    )
    space = ParameterSpace((ParameterCoordinate("gain_b", GAIN_B, 0.0, 4.0, unit="dimensionless"),), _plant())
    table = build_assumption_table((fitted, fixed, pump), _plant(), space)
    return build_assumption_evidence(
        table,
        inputs={"historian": b"synthetic historian"},
        git_sha="abc123",
        timing_convention="steady-state values over the whole run",
    )


def test_json_round_trip_restores_an_equal_record() -> None:
    """Reading saved JSON back gives the same rows, inputs and provenance."""
    evidence = _evidence()

    assert from_json(to_json(evidence)) == evidence


def test_edited_json_is_refused_by_the_evidence_hash() -> None:
    """Changing a saved assumption without updating the hash makes the file unreadable as evidence."""
    edited = to_json(_evidence()).replace("synthetic bounds", "edited bounds")

    with pytest.raises(ValueError, match="hash"):
        from_json(edited)


def test_markdown_lists_fitted_bounds_and_escapes_table_cells() -> None:
    """The fitted row carries its bounds, and a pipe inside a decision cannot break the table."""
    markdown = to_markdown(_evidence())

    assert f"| 0 | gain_b | {GAIN_B} | 2.0 | 0.0 | 4.0 | dimensionless | assumed | synthetic bounds |" in markdown
    assert "sizing \\| mixing of tank B" in markdown
    assert f"| {PUMP_RAMP} | 0.5 | h-1 | datasheet |" in markdown


def test_markdown_and_json_come_from_the_same_evidence_hash() -> None:
    """Both renderings cite the one hash, so a reader can match a report to its saved file."""
    evidence = _evidence()
    digest = evidence.provenance.data_sha256

    assert digest in to_markdown(evidence)
    assert json.loads(to_json(evidence))["provenance"]["data_sha256"] == digest
