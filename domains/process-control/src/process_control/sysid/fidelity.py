"""Ground-truth fidelity check declarations and results."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from process_control.sysid.trace import UniformTrace
from process_control.sysid.windows import TraceWindow


@dataclass(frozen=True, slots=True)
class Rule1Tolerance:
    """Measured absolute and relative error limits for one signal."""

    signal: str
    absolute: float
    relative: float

    def __post_init__(self) -> None:
        if not self.signal:
            raise ValueError("Rule 1 signal must not be empty")
        if not all(isfinite(value) and value >= 0.0 for value in (self.absolute, self.relative)):
            raise ValueError("Rule 1 tolerances must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class Rule2Tolerance:
    """Maximum permitted regression from a named reference scorecard metric."""

    metric: str
    absolute: float

    def __post_init__(self) -> None:
        if not self.metric or not isfinite(self.absolute) or self.absolute < 0.0:
            raise ValueError("Rule 2 metric and finite non-negative tolerance are required")


@dataclass(frozen=True, slots=True)
class RegressionResult:
    """Metric delta against a reference, independent of Rule 1 acceptance."""

    metric: str
    reference: float
    candidate: float
    delta: float
    tolerance: float
    passed: bool


@dataclass(frozen=True, slots=True)
class BlockCheckSpec:
    """Named Rule 1 tolerances applied to each selected trace block."""

    tolerances: tuple[Rule1Tolerance, ...]

    def __post_init__(self) -> None:
        names = tuple(item.signal for item in self.tolerances)
        if not names or len(set(names)) != len(names):
            raise ValueError("Rule 1 signals must be non-empty and unique")


@dataclass(frozen=True, slots=True)
class BlockCheckResult:
    """Measured Rule 1 errors for one named signal block."""

    signal: str
    valid_count: int
    maximum_absolute_error: float
    maximum_relative_error: float
    passed: bool


@dataclass(frozen=True, slots=True)
class FidelityMetric:
    """One named measured metric included in a fidelity report."""

    name: str
    value: float
    unit: str
    valid_count: int


@dataclass(frozen=True, slots=True)
class FidelityReport:
    """Rule 1 block checks, scorecard metrics, and replay failure counts."""

    rule1: tuple[BlockCheckResult, ...]
    metrics: tuple[FidelityMetric, ...] = ()
    failure_count: int = 0

    @property
    def passed(self) -> bool:
        """Return whether every Rule 1 block has measured evidence and passes."""
        return self.failure_count == 0 and bool(self.rule1) and all(item.passed for item in self.rule1)


def render_fidelity_report(report: FidelityReport) -> str:
    """Render report records as stable Markdown for review and archival."""
    lines = ["# Fidelity report", "", f"Rule 1: {'PASS' if report.passed else 'FAIL'}", ""]
    lines.extend(
        (
            "## Rule 1 blocks",
            "",
            "| Signal | Rows | Max abs error | Max rel error | Result |",
            "|---|---:|---:|---:|---|",
        )
    )
    lines.extend(
        f"| {item.signal} | {item.valid_count} | {item.maximum_absolute_error:.8g} | "
        f"{item.maximum_relative_error:.8g} | {'PASS' if item.passed else 'FAIL'} |"
        for item in report.rule1
    )
    lines.extend(
        ("", "## Metrics", "", "| Metric | Value | Unit | Rows |", "|---|---:|---|---:|")
    )
    lines.extend(
        f"| {item.name} | {item.value:.8g} | {item.unit} | {item.valid_count} |"
        for item in report.metrics
    )
    lines.extend(("", f"Replay failures: {report.failure_count}"))
    return "\n".join(lines) + "\n"


def compare_regression(
    reference: tuple[FidelityMetric, ...],
    candidate: tuple[FidelityMetric, ...],
    tolerances: tuple[Rule2Tolerance, ...],
) -> tuple[RegressionResult, ...]:
    """Measure Rule 2 deltas without changing the ground-truth Rule 1 result."""
    reference_by_name = {item.name: item for item in reference}
    candidate_by_name = {item.name: item for item in candidate}
    tolerance_by_name = {item.metric: item for item in tolerances}
    if len(tolerance_by_name) != len(tolerances):
        raise ValueError("Rule 2 metrics must be unique")
    if (
        set(tolerance_by_name) - reference_by_name.keys()
        or set(tolerance_by_name) - candidate_by_name.keys()
    ):
        raise ValueError("each Rule 2 metric must exist in both scorecards")
    results = []
    for name, tolerance in tolerance_by_name.items():
        baseline = reference_by_name[name]
        current = candidate_by_name[name]
        if baseline.unit != current.unit:
            raise ValueError(f"Rule 2 metric {name!r} units must match")
        delta = current.value - baseline.value
        results.append(
            RegressionResult(
                name,
                baseline.value,
                current.value,
                delta,
                tolerance.absolute,
                abs(delta) <= tolerance.absolute,
            )
        )
    return tuple(results)


def check_rule1_block(
    reference: UniformTrace,
    candidate: UniformTrace,
    window: TraceWindow,
    spec: BlockCheckSpec,
    masks: tuple[str, ...] = (),
) -> tuple[BlockCheckResult, ...]:
    """Check named candidate signals against measured ground-truth tolerances."""
    if reference.sample_period != candidate.sample_period or reference.n_steps != candidate.n_steps:
        raise ValueError("Rule 1 traces must share a time grid")
    if not np.array_equal(np.asarray(reference.time), np.asarray(candidate.time)):
        raise ValueError("Rule 1 timestamps must match")
    if not 0 <= window.start < window.stop <= reference.n_steps:
        raise ValueError("Rule 1 window must lie within both traces")
    if set(masks) - reference.arrays.masks.keys() or set(masks) - candidate.arrays.masks.keys():
        raise ValueError("Rule 1 masks must exist in both traces")
    reference_specs = {item.spec.name: item.spec for item in reference.schema.signals}
    candidate_specs = {item.spec.name: item.spec for item in candidate.schema.signals}
    results = []
    for tolerance in spec.tolerances:
        if tolerance.signal not in reference_specs or tolerance.signal not in candidate_specs:
            raise ValueError(f"Rule 1 signal {tolerance.signal!r} must exist in both traces")
        if reference_specs[tolerance.signal].unit != candidate_specs[tolerance.signal].unit:
            raise ValueError(f"Rule 1 signal {tolerance.signal!r} units must match")
        reference_values = np.asarray(reference.channels[tolerance.signal])[window.start : window.stop]
        candidate_values = np.asarray(candidate.channels[tolerance.signal])[window.start : window.stop]
        ref_column = next(item.offset for item in reference.schema.signals if item.spec.name == tolerance.signal)
        candidate_column = next(item.offset for item in candidate.schema.signals if item.spec.name == tolerance.signal)
        valid = np.asarray(reference.arrays.valid[window.start : window.stop, ref_column]).copy()
        valid &= np.asarray(candidate.arrays.valid[window.start : window.stop, candidate_column])
        for name in masks:
            reference_mask = np.asarray(reference.arrays.masks[name])
            candidate_mask = np.asarray(candidate.arrays.masks[name])
            if reference_mask.shape != (reference.n_steps,) or not np.array_equal(reference_mask, candidate_mask):
                raise ValueError(f"Rule 1 mask {name!r} must be aligned in both traces")
            valid &= reference_mask[window.start : window.stop]
        valid &= np.isfinite(reference_values) & np.isfinite(candidate_values)
        absolute = np.abs(candidate_values[valid] - reference_values[valid])
        limits = tolerance.absolute + tolerance.relative * np.abs(reference_values[valid])
        relative = absolute / np.maximum(np.abs(reference_values[valid]), np.finfo(float).tiny)
        results.append(
            BlockCheckResult(
                signal=tolerance.signal,
                valid_count=int(valid.sum()),
                maximum_absolute_error=float(absolute.max(initial=0.0)),
                maximum_relative_error=float(relative.max(initial=0.0)),
                passed=bool(valid.any() and np.all(absolute <= limits)),
            )
        )
    return tuple(results)
