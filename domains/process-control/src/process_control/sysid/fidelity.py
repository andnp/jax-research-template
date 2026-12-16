"""Ground-truth fidelity check declarations and results."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp
import numpy as np

from process_control.sysid.runner import BoundReplayResult
from process_control.sysid.trace import SamplingKind, UniformTrace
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
class PairedTraceDiagnostic:
    """First aligned state-term departure from the measured trajectory."""

    row_index: int | None
    term: str | None
    reference_value: float | None
    model_value: float | None
    absolute_gap: float | None


@dataclass(frozen=True, slots=True)
class InterventionDiagnostic:
    """Whether matching a suspected input closes its paired state gap."""

    cause: str
    state_term: str
    cause_match: bool
    gap_before: float
    gap_after: float
    gap_closed: bool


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
    sampling_kind: SamplingKind = SamplingKind.POINT
    averaging_method: str = "point-at-end"


@dataclass(frozen=True, slots=True)
class ComparisonPairs:
    """Recorded and predicted values paired at canonical timestamps."""

    row_indices: np.ndarray
    recorded: np.ndarray
    predicted: np.ndarray
    sampling_kind: SamplingKind
    averaging_method: str
    aligned_mask: np.ndarray


def score_comparison_pairs(
    pairs: ComparisonPairs,
    tolerance: Rule1Tolerance,
    valid: np.ndarray,
) -> BlockCheckResult:
    """Measure aligned comparison pairs against one Rule 1 tolerance."""
    if valid.shape != pairs.recorded.shape or valid.dtype != np.bool_:
        raise ValueError("comparison validity must be a boolean vector matching the pairs")
    selected = valid & pairs.aligned_mask & np.isfinite(pairs.recorded) & np.isfinite(pairs.predicted)
    absolute = np.abs(pairs.predicted[selected] - pairs.recorded[selected])
    limits = tolerance.absolute + tolerance.relative * np.abs(pairs.recorded[selected])
    relative = absolute / np.maximum(np.abs(pairs.recorded[selected]), np.finfo(float).eps)
    return BlockCheckResult(
        signal=tolerance.signal,
        valid_count=int(selected.sum()),
        maximum_absolute_error=float(absolute.max(initial=0.0)),
        maximum_relative_error=float(relative.max(initial=0.0)),
        passed=bool(selected.any() and np.all(absolute <= limits)),
        sampling_kind=pairs.sampling_kind,
        averaging_method=pairs.averaging_method,
    )


def build_comparison_pairs(
    recorded: np.ndarray,
    predicted: np.ndarray,
    sampling_kind: SamplingKind,
    initial_prediction: float | None = None,
    substep_predictions: np.ndarray | None = None,
) -> ComparisonPairs:
    """Align interval-end predictions with point samples or composite bucket averages."""
    if recorded.ndim != 1 or predicted.ndim != 1 or recorded.shape != predicted.shape:
        raise ValueError("recorded and predicted values must be aligned vectors")
    if sampling_kind is SamplingKind.BUCKET and substep_predictions is None:
        raise ValueError("bucket comparisons require model substep sensor readings")
    aligned, mask = align_predictions(
        jnp.asarray(predicted),
        sampling_kind,
        initial_prediction,
        None if substep_predictions is None else jnp.asarray(substep_predictions),
    )
    if sampling_kind is SamplingKind.POINT:
        averaging_method = "point-at-end"
    else:
        if substep_predictions is None:
            raise ValueError("bucket comparisons require model substep sensor readings")
        averaging_method = f"composite-trapezoid ({substep_predictions.shape[1]} substeps)"
        if initial_prediction is None:
            averaging_method += "; row 0 omitted without initial reading"
    return ComparisonPairs(
        np.arange(recorded.size),
        recorded,
        np.asarray(aligned),
        sampling_kind,
        averaging_method,
        np.asarray(mask),
    )


def align_predictions(
    predictions: jnp.ndarray,
    sampling_kind: SamplingKind,
    initial_prediction: float | jnp.ndarray | None = None,
    substep_predictions: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Align predictions to point readings or composite bucket means at fixed shape."""
    if sampling_kind is SamplingKind.POINT:
        aligned = jnp.concatenate((predictions[:1], predictions[:-1]))
        return aligned, jnp.arange(predictions.shape[0]) > 0
    if substep_predictions is None:
        raise ValueError("bucket alignment requires model substep sensor readings")
    if (
        substep_predictions.ndim != predictions.ndim + 1
        or substep_predictions.shape[0] != predictions.shape[0]
        or substep_predictions.shape[2:] != predictions.shape[1:]
        or substep_predictions.shape[1] == 0
    ):
        raise ValueError("substep predictions must align to rows and have at least one substep")
    endpoints = substep_predictions.at[:, -1].set(predictions)
    first_start = (
        substep_predictions[0, 0]
        if initial_prediction is None
        else jnp.asarray(initial_prediction)
    )
    starts = jnp.concatenate((jnp.expand_dims(first_start, 0), predictions[:-1]), axis=0)
    boundaries = jnp.concatenate((jnp.expand_dims(starts, 1), endpoints), axis=1)
    interval_averages = jnp.mean((boundaries[:, :-1] + boundaries[:, 1:]) * 0.5, axis=1)
    aligned_mask = jnp.ones((predictions.shape[0],), dtype=jnp.bool_).at[0].set(
        initial_prediction is not None
    )
    return interval_averages, aligned_mask


@dataclass(frozen=True, slots=True)
class Rule1EstimateResult:
    """Rule 1 result for one aggregate estimate and its ground-truth interval."""

    signal: str
    reference: float
    candidate: float
    interval: tuple[float, float] | None
    absolute_error: float
    practical_limit: float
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
    paired_trace: PairedTraceDiagnostic | None = None
    intervention: InterventionDiagnostic | None = None
    regressions: tuple[RegressionResult, ...] = ()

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
            "| Signal | Sampling | Averaging | Rows | Max abs error | Max rel error | Result |",
            "|---|---|---|---:|---:|---:|---|",
        )
    )
    lines.extend(
        f"| {item.signal} | {item.sampling_kind.value} | {item.averaging_method} | {item.valid_count} | {item.maximum_absolute_error:.8g} | "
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
    if report.paired_trace is not None:
        item = report.paired_trace
        lines.extend(
            (
                "",
                "## Paired trace",
                "",
                f"First departure row: {item.row_index}; term: {item.term}; gap: {item.absolute_gap}",
            )
        )
    if report.intervention is not None:
        item = report.intervention
        lines.extend(
            (
                "",
                "## Intervention",
                "",
                f"Cause {item.cause} matched: {item.cause_match}; state term: {item.state_term}; "
                f"gap before: {item.gap_before:.8g}; gap after: {item.gap_after:.8g}; "
                f"closed: {item.gap_closed}",
            )
        )
    if report.regressions:
        lines.extend(
            ("", "## Rule 2 regressions", "", "| Metric | Reference | Candidate | Delta | Result |", "|---|---:|---:|---:|---|")
        )
        lines.extend(
            f"| {item.metric} | {item.reference:.8g} | {item.candidate:.8g} | "
            f"{item.delta:.8g} | {'PASS' if item.passed else 'FAIL'} |"
            for item in report.regressions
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
    replay: BoundReplayResult,
    window: TraceWindow,
    spec: BlockCheckSpec,
    masks: tuple[str, ...] = (),
) -> tuple[BlockCheckResult, ...]:
    """Check replay predictions against measured values using declared sampling alignment."""
    if replay.arrays.time.shape != reference.arrays.time.shape or not np.array_equal(
        np.asarray(reference.time), np.asarray(replay.arrays.time)
    ):
        raise ValueError("Rule 1 replay must use the reference trace time grid")
    if not 0 <= window.start < window.stop <= reference.n_steps:
        raise ValueError("Rule 1 window must lie within both traces")
    if set(masks) - reference.arrays.masks.keys() or set(masks) - replay.arrays.masks.keys():
        raise ValueError("Rule 1 masks must exist in both traces")
    reference_specs = {item.spec.name: item.spec for item in reference.schema.signals}
    results = []
    for tolerance in spec.tolerances:
        if tolerance.signal not in reference_specs:
            raise ValueError(f"Rule 1 signal {tolerance.signal!r} must exist in the reference trace")
        reference_spec = reference_specs[tolerance.signal]
        ref_column = next(item.offset for item in reference.schema.signals if item.spec.name == tolerance.signal)
        recorded_values = np.asarray(reference.channels[tolerance.signal])
        category, separator, sensor = (reference_spec.target or "").partition(".")
        if not separator or category != "sensor" or sensor not in replay.arrays.predicted_sensors:
            raise ValueError(
                f"Rule 1 signal {tolerance.signal!r} must target a replay sensor with the same name"
            )
        substep_predictions = None
        if reference_spec.sampling_kind is SamplingKind.BUCKET:
            if sensor not in replay.arrays.status.substep_sensors:
                raise ValueError(f"bucket Rule 1 signal {tolerance.signal!r} requires captured substep readings")
            substep_predictions = np.asarray(replay.arrays.status.substep_sensors[sensor])
        pairs = build_comparison_pairs(
            recorded_values,
            np.asarray(replay.arrays.predicted_sensors[sensor]),
            reference_spec.sampling_kind,
            float(np.asarray(replay.arrays.initial_sensors[sensor]))
            if reference_spec.sampling_kind is SamplingKind.BUCKET
            else None,
            substep_predictions,
        )
        rows = pairs.row_indices
        steps = np.maximum(rows - 1, 0) if reference_spec.sampling_kind is SamplingKind.POINT else rows
        valid = np.asarray(reference.arrays.valid[rows, ref_column]).copy()
        valid &= pairs.aligned_mask
        valid &= (rows >= window.start) & (rows < window.stop)
        valid &= np.asarray(replay.arrays.status.sensors_valid)[steps]
        valid &= np.asarray(replay.arrays.status.exogenous_valid)[steps]
        valid &= ~np.asarray(replay.arrays.status.held_last_good)[steps]
        for name in masks:
            reference_mask = np.asarray(reference.arrays.masks[name])
            if reference_mask.shape != (reference.n_steps,):
                raise ValueError(f"Rule 1 mask {name!r} must have one value per trace row")
            valid &= reference_mask[rows]
        results.append(score_comparison_pairs(pairs, tolerance, valid))
    return tuple(results)


def check_rule1_estimate(
    tolerance: Rule1Tolerance,
    reference: float,
    candidate: float,
    interval: tuple[float, float] | None,
) -> Rule1EstimateResult:
    """Pass an aggregate estimate inside its ground-truth interval or practical band."""
    if not isfinite(reference) or not isfinite(candidate):
        raise ValueError("Rule 1 estimates must be finite")
    if interval is not None and (
        not all(isfinite(value) for value in interval) or interval[0] > interval[1]
    ):
        raise ValueError("Rule 1 interval must be finite and ordered")
    error = abs(candidate - reference)
    practical_limit = tolerance.absolute + tolerance.relative * abs(reference)
    within_interval = interval is not None and interval[0] <= candidate <= interval[1]
    has_practical_band = tolerance.absolute > 0.0 or tolerance.relative > 0.0
    passed = within_interval or (has_practical_band and error <= practical_limit)
    return Rule1EstimateResult(
        tolerance.signal,
        reference,
        candidate,
        interval,
        error,
        practical_limit,
        passed,
    )


def first_paired_departure(
    time: np.ndarray,
    reference: dict[str, np.ndarray],
    model: dict[str, np.ndarray],
    tolerances: tuple[Rule1Tolerance, ...],
) -> PairedTraceDiagnostic:
    """Find the first named state departure after converting aligned values to float64."""
    if time.ndim != 1 or not tolerances:
        raise ValueError("paired time must be a vector and tolerances must be declared")
    reference_values = {name: np.asarray(value, dtype=np.float64) for name, value in reference.items()}
    model_values = {name: np.asarray(value, dtype=np.float64) for name, value in model.items()}
    for tolerance in tolerances:
        if tolerance.signal not in reference_values or tolerance.signal not in model_values:
            raise ValueError(f"paired term {tolerance.signal!r} must exist in both traces")
        if reference_values[tolerance.signal].shape != time.shape or model_values[tolerance.signal].shape != time.shape:
            raise ValueError("paired term vectors must align to the time vector")
    for row in range(len(time)):
        for tolerance in tolerances:
            expected = reference_values[tolerance.signal][row]
            actual = model_values[tolerance.signal][row]
            if not np.isfinite(expected) or not np.isfinite(actual):
                continue
            gap = abs(float(actual - expected))
            if gap > tolerance.absolute + tolerance.relative * abs(float(expected)):
                return PairedTraceDiagnostic(row, tolerance.signal, float(expected), float(actual), gap)
    return PairedTraceDiagnostic(None, None, None, None, None)


def assess_intervention(
    cause: str,
    state_term: str,
    cause_reference: np.ndarray,
    cause_applied: np.ndarray,
    state_reference: np.ndarray,
    state_before: np.ndarray,
    state_after: np.ndarray,
    cause_tolerance: float,
    state_tolerance: float,
) -> InterventionDiagnostic:
    """Check that matching one suspected cause closes its aligned state gap."""
    values = (cause_reference, cause_applied, state_reference, state_before, state_after)
    if not cause or not state_term or not all(value.shape == values[0].shape for value in values):
        raise ValueError("intervention names and aligned value vectors are required")
    if not all(isfinite(value) and value >= 0.0 for value in (cause_tolerance, state_tolerance)):
        raise ValueError("intervention tolerances must be finite and non-negative")
    cause_gap = np.abs(cause_applied.astype(np.float64) - cause_reference.astype(np.float64))
    before_gap = np.abs(state_before.astype(np.float64) - state_reference.astype(np.float64))
    after_gap = np.abs(state_after.astype(np.float64) - state_reference.astype(np.float64))
    finite = np.isfinite(cause_gap) & np.isfinite(before_gap) & np.isfinite(after_gap)
    if not finite.any():
        raise ValueError("intervention requires at least one finite aligned sample")
    cause_match = bool(np.all(cause_gap[finite] <= cause_tolerance))
    maximum_before = float(before_gap[finite].max())
    maximum_after = float(after_gap[finite].max())
    return InterventionDiagnostic(
        cause,
        state_term,
        cause_match,
        maximum_before,
        maximum_after,
        cause_match and maximum_after <= state_tolerance and maximum_after < maximum_before,
    )
