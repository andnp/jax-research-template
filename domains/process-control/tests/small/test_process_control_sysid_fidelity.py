"""Contracts for ground-truth Rule 1 fidelity checks."""

import jax.numpy as jnp
import numpy as np
from process_control.sysid.fidelity import (
    BlockCheckResult,
    BlockCheckSpec,
    FidelityMetric,
    FidelityReport,
    Rule1Tolerance,
    Rule2Tolerance,
    assess_intervention,
    build_comparison_pairs,
    check_rule1_block,
    check_rule1_estimate,
    compare_regression,
    first_paired_departure,
    render_fidelity_report,
)
from process_control.sysid.resampling import canonicalize
from process_control.sysid.trace import SamplingKind, SignalRole, SignalSeries, SignalSpec
from process_control.sysid.windows import TraceWindow


def _trace(values: list[float]):
    time = jnp.arange(len(values), dtype=jnp.float32)
    return canonicalize(
        (SignalSeries(time, jnp.asarray(values), SignalSpec("y", SignalRole.MEASUREMENT, "unit")),),
        time,
        1.0,
    )


def test_rule1_uses_explicit_absolute_and_relative_tolerances() -> None:
    """Measure each valid row against the caller's declared tolerance formula."""
    reference = _trace([2.0, 4.0, 8.0])
    candidate = _trace([2.1, 4.5, 8.9])
    spec = BlockCheckSpec((Rule1Tolerance("y", absolute=0.11, relative=0.01),))

    result = check_rule1_block(reference, candidate, TraceWindow(0, 3, 3, 3), spec)

    assert result[0].valid_count == 3
    assert result[0].maximum_absolute_error > 0.89
    assert not result[0].passed


def test_rule1_fails_when_the_block_has_no_measured_rows() -> None:
    """Do not treat an empty evidence block as a successful validation."""
    reference = _trace([float("nan"), float("nan")])

    result = check_rule1_block(
        reference,
        reference,
        TraceWindow(0, 2, 0, 2),
        BlockCheckSpec((Rule1Tolerance("y", 0.0, 0.0),)),
    )

    assert result[0].valid_count == 0
    assert not result[0].passed


def test_rule1_relative_error_uses_a_safe_zero_reference_denominator() -> None:
    """Keep relative error finite when a valid reference sample is zero."""
    reference = _trace([0.0, 1.0])
    candidate = _trace([0.5, 1.0])

    result = check_rule1_block(
        reference,
        candidate,
        TraceWindow(0, 2, 2, 2),
        BlockCheckSpec((Rule1Tolerance("y", absolute=0.0, relative=0.0),)),
    )

    assert np.isfinite(result[0].maximum_relative_error)
    assert result[0].maximum_relative_error < 3e15


def test_point_sample_pairs_prediction_with_next_boundary() -> None:
    """Match each interval-end prediction with the next timestamp's point sample."""
    pairs = build_comparison_pairs(
        np.array([10.0, 11.0, 12.0]),
        np.array([11.0, 12.0, 13.0]),
        SamplingKind.POINT,
    )

    assert np.array_equal(pairs.row_indices, np.array([1, 2]))
    assert np.array_equal(pairs.recorded, np.array([11.0, 12.0]))
    assert np.array_equal(pairs.predicted, np.array([11.0, 12.0]))


def test_bucket_average_pairs_with_its_starting_interval() -> None:
    """Match an interval-end prediction with the bucket average for that interval."""
    pairs = build_comparison_pairs(
        np.array([10.0, 11.0, 12.0]),
        np.array([10.0, 11.0, 12.0]),
        SamplingKind.BUCKET,
    )

    assert np.array_equal(pairs.row_indices, np.array([0, 1, 2]))
    assert np.array_equal(pairs.recorded, pairs.predicted)


def test_rule1_aggregate_estimate_accepts_interval_or_practical_tolerance() -> None:
    """Apply the existing OR rule to aggregate estimates and bootstrap intervals."""
    tolerance = Rule1Tolerance("penetration", absolute=0.15, relative=0.0)

    interval_result = check_rule1_estimate(tolerance, 0.0, 0.2, (0.1, 0.3))
    tolerance_result = check_rule1_estimate(tolerance, 0.0, 0.15, (0.2, 0.3))
    failed_result = check_rule1_estimate(tolerance, 0.0, 0.16, (0.2, 0.3))

    assert interval_result.passed
    assert tolerance_result.passed
    assert not failed_result.passed


def test_rule1_interval_only_estimate_requires_an_interval() -> None:
    """Do not let exact equality manufacture evidence for an interval-only block."""
    result = check_rule1_estimate(Rule1Tolerance("loop_gain", 0.0, 0.0), 2.0, 2.0, None)

    assert not result.passed


def test_rule1_excludes_rows_outside_the_declared_operating_mask() -> None:
    """Do not score a valid-looking sample from outside the selected operating regime."""
    reference = _trace([2.0, 4.0, 8.0])
    candidate = _trace([2.0, 100.0, 8.0])
    mask = jnp.array([True, False, True])
    reference.arrays.masks["operating"] = mask
    candidate.arrays.masks["operating"] = mask

    result = check_rule1_block(
        reference,
        candidate,
        TraceWindow(0, 3, 3, 3),
        BlockCheckSpec((Rule1Tolerance("y", 0.0, 0.0),)),
        masks=("operating",),
    )

    assert result[0].valid_count == 2
    assert result[0].passed


def test_rule2_regression_does_not_change_ground_truth_report_status() -> None:
    """Keep baseline regressions separate from the Rule 1 acceptance verdict."""
    regression = compare_regression(
        (FidelityMetric("cost", 2.0, "currency", 4),),
        (FidelityMetric("cost", 3.0, "currency", 4),),
        (Rule2Tolerance("cost", 0.5),),
    )
    report = FidelityReport((), metrics=(FidelityMetric("cost", 3.0, "currency", 4),))

    assert regression[0].delta == 1.0
    assert not regression[0].passed
    assert not report.passed
    assert "Rule 1: FAIL" in render_fidelity_report(report)


def test_rule2_failure_does_not_fail_a_passing_rule1_report() -> None:
    """A Rule 2 baseline delta never gates the ground-truth Rule 1 verdict."""
    result = compare_regression(
        (FidelityMetric("cost", 2.0, "currency", 4),),
        (FidelityMetric("cost", 4.0, "currency", 4),),
        (Rule2Tolerance("cost", 0.5),),
    )
    report = FidelityReport(
        (BlockCheckResult("sensor", 2, 0.0, 0.0, True),),
        regressions=result,
    )

    assert report.passed
    assert "Rule 2 regressions" in render_fidelity_report(report)


def test_paired_departure_uses_float64_and_names_the_first_state_term() -> None:
    """Find the earliest above-tolerance departure without losing float64 resolution."""
    result = first_paired_departure(
        np.array([0.0, 1.0]),
        {"inventory": np.array([1.0, 1.0], dtype=np.float64)},
        {"inventory": np.array([1.0, 1.00000001], dtype=np.float64)},
        (Rule1Tolerance("inventory", 1e-9, 0.0),),
    )
    assert result.row_index == 1
    assert result.term == "inventory"
    assert result.absolute_gap is not None and result.absolute_gap > 1e-9


def test_intervention_requires_matching_cause_and_closed_state_gap() -> None:
    """Report closure only after the suspected input matches the measured cause."""
    result = assess_intervention(
        "feed_flow",
        "inventory",
        np.array([2.0, 3.0]),
        np.array([2.0, 3.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, 0.5]),
        np.array([0.0, 0.0]),
        cause_tolerance=0.0,
        state_tolerance=1e-6,
    )
    assert result.cause_match
    assert result.gap_closed
