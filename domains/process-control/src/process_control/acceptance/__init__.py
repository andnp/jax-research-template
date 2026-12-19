"""Build-agnostic acceptance suite: adapter types, reporting, gates and the one-call runner (ADR 008).

No published source: implements ADR 008.
"""

from process_control.acceptance.adapter import Build, Coordinate, ParameterVector, PyTree, Step
from process_control.acceptance.faults import FaultCase
from process_control.acceptance.heldout import SensorThreshold
from process_control.acceptance.report import GateResult, Verdict
from process_control.acceptance.suite import (
    AcceptanceConfig,
    AcceptanceReport,
    AccountingInput,
    BatchedInput,
    BoundaryInput,
    ClosureInput,
    DelayInput,
    FaultInput,
    HeldoutInput,
    SpillInput,
    run_acceptance,
)

__all__ = [
    "AccountingInput",
    "AcceptanceConfig",
    "AcceptanceReport",
    "BatchedInput",
    "Build",
    "BoundaryInput",
    "ClosureInput",
    "Coordinate",
    "DelayInput",
    "FaultCase",
    "FaultInput",
    "GateResult",
    "HeldoutInput",
    "ParameterVector",
    "PyTree",
    "SensorThreshold",
    "SpillInput",
    "Step",
    "Verdict",
    "run_acceptance",
]
