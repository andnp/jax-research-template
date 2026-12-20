"""Build-agnostic acceptance suite: adapter types, reporting, gates and the one-call runner (ADR 008).

No published source: implements ADR 008.
"""

from process_control.acceptance.adapter import Build, Coordinate, ParameterVector, PyTree, Step
from process_control.acceptance.faults import (
    FaultMutation,
    drop_spill,
    sensor_gain,
    sensor_offset,
    sensor_to_action,
    shift_sensor_boundary,
    transfer_sign,
)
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
    "FaultInput",
    "FaultMutation",
    "GateResult",
    "HeldoutInput",
    "ParameterVector",
    "PyTree",
    "SensorThreshold",
    "SpillInput",
    "Step",
    "Verdict",
    "drop_spill",
    "run_acceptance",
    "sensor_gain",
    "sensor_offset",
    "sensor_to_action",
    "shift_sensor_boundary",
    "transfer_sign",
]
