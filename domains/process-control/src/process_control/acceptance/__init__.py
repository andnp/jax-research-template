"""Build-agnostic acceptance suite: adapter types, reporting and gates (ADR 008).

No published source: implements ADR 008.
"""

from process_control.acceptance.adapter import Build, Coordinate, ParameterVector, PyTree, Step
from process_control.acceptance.report import GateResult, Verdict

__all__ = [
    "Build",
    "Coordinate",
    "GateResult",
    "ParameterVector",
    "PyTree",
    "Step",
    "Verdict",
]
