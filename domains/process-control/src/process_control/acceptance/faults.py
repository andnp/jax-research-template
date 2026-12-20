"""Gate G7: the suite must reject every injected fault and accept the unfaulted reference build.

No published source: implements ADR 008.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from process_control.acceptance.report import GateResult, Verdict, unavailable

GATE = "G7 fault injection"


@dataclass(frozen=True, slots=True)
class FaultCase:
    """A named fault and the gate runs on the faulted build that must reject it."""

    name: str
    run: Callable[[], Sequence[GateResult]]


def fault_injection(cases: Sequence[FaultCase], *, reference: Callable[[], Sequence[GateResult]]) -> GateResult:
    """Require every fault to fail a gate and available reference gates to pass."""
    if not cases:
        return unavailable(GATE, "no faults were provided")
    names = [case.name for case in cases]
    if len(set(names)) != len(names):
        raise ValueError("fault case names must be unique")

    reference_results = reference()
    available_reference = [
        result for result in reference_results if result.verdict not in (Verdict.UNAVAILABLE, Verdict.NOT_APPLICABLE)
    ]
    not_passing = [f"{result.gate} ({result.verdict})" for result in available_reference if result.verdict is not Verdict.PASS]
    outcomes = {case.name: case.run() for case in cases}
    undetected = [name for name in names if not any(result.verdict is Verdict.FAIL for result in outcomes[name])]

    if not available_reference or not_passing:
        verdict = Verdict.FAIL
        reason = f"reference build does not pass: {', '.join(not_passing) or 'no available gate results'}"
    elif undetected:
        verdict = Verdict.FAIL
        reason = f"undetected faults: {', '.join(undetected)}"
    else:
        verdict = Verdict.PASS
        reason = f"all {len(cases)} faults detected and the reference build passes"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=len(cases),
        held=0,
        invalid=0,
        failed=0,
        threshold=None,
        worst_case=None,
    )
