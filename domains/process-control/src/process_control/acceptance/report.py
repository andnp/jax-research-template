"""Gate verdicts in the form the SPEC requires for every acceptance check.

No published source: implements ADR 008.
"""

from dataclasses import dataclass
from enum import StrEnum


class Verdict(StrEnum):
    """Outcome of one gate; unavailable never counts as a pass."""

    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class GateResult:
    """Verdict with its reason, interval counts, threshold and worst case."""

    gate: str
    verdict: Verdict
    reason: str
    evaluated: int
    held: int
    invalid: int
    failed: int
    threshold: float | None
    worst_case: float | None


def unavailable(gate: str, reason: str) -> GateResult:
    """Result for a gate that could not run; it never counts as a pass."""
    return GateResult(gate, Verdict.UNAVAILABLE, reason, 0, 0, 0, 0, None, None)
