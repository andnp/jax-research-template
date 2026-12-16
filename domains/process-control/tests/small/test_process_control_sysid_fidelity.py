"""Contracts for ground-truth Rule 1 fidelity checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.sysid.fidelity import (
    BlockCheckResult,
    FidelityMetric,
    FidelityReport,
    Rule1Tolerance,
    Rule2Tolerance,
    align_predictions,
    assess_intervention,
    build_comparison_pairs,
    check_rule1_estimate,
    compare_regression,
    first_paired_departure,
    render_fidelity_report,
    score_comparison_pairs,
)
from process_control.sysid.trace import SamplingKind


def test_rule1_uses_explicit_absolute_and_relative_tolerances() -> None:
    """Measure each valid row against the caller's declared tolerance formula."""
    pairs = build_comparison_pairs(
        np.array([2.0, 4.0, 8.0]),
        np.array([2.1, 4.5, 8.9]),
        SamplingKind.BUCKET,
        initial_prediction=2.1,
        substep_predictions=np.array([[2.1], [4.5], [8.9]]),
    )
    result = score_comparison_pairs(
        pairs,
        Rule1Tolerance("y", absolute=0.11, relative=0.01),
        np.ones(3, dtype=bool),
    )

    assert result.valid_count == 3
    assert result.maximum_absolute_error > 0.89
    assert not result.passed


def test_rule1_fails_when_the_block_has_no_measured_rows() -> None:
    """Do not treat an empty evidence block as a successful validation."""
    pairs = build_comparison_pairs(
        np.array([float("nan"), float("nan")]),
        np.array([1.0, 1.0]),
        SamplingKind.BUCKET,
        substep_predictions=np.array([[1.0], [1.0]]),
    )
    result = score_comparison_pairs(
        pairs,
        Rule1Tolerance("y", 0.0, 0.0),
        np.zeros(2, dtype=bool),
    )

    assert result.valid_count == 0
    assert not result.passed


def test_rule1_relative_error_uses_a_safe_zero_reference_denominator() -> None:
    """Keep relative error finite when a valid reference sample is zero."""
    pairs = build_comparison_pairs(
        np.array([0.0, 1.0]),
        np.array([0.5, 1.0]),
        SamplingKind.BUCKET,
        initial_prediction=0.0,
        substep_predictions=np.array([[0.5], [1.0]]),
    )
    result = score_comparison_pairs(
        pairs,
        Rule1Tolerance("y", absolute=0.0, relative=0.0),
        np.ones(2, dtype=bool),
    )

    assert np.isfinite(result.maximum_relative_error)
    assert result.maximum_relative_error < 3e15


def test_point_sample_pairs_prediction_with_next_boundary() -> None:
    """Match each interval-end prediction with the next timestamp's point sample."""
    pairs = build_comparison_pairs(
        np.array([10.0, 11.0, 12.0]),
        np.array([11.0, 12.0, 13.0]),
        SamplingKind.POINT,
    )

    assert np.array_equal(pairs.row_indices, np.array([0, 1, 2]))
    assert np.array_equal(pairs.recorded, np.array([10.0, 11.0, 12.0]))
    assert np.array_equal(pairs.predicted, np.array([11.0, 11.0, 12.0]))
    assert np.array_equal(pairs.aligned_mask, np.array([False, True, True]))


def test_bucket_average_pairs_with_its_starting_interval() -> None:
    """Match an interval-end prediction with the bucket average for that interval."""
    pairs = build_comparison_pairs(
        np.array([10.5, 11.5, 12.5]),
        np.array([11.0, 12.0, 13.0]),
        SamplingKind.BUCKET,
        initial_prediction=10.0,
        substep_predictions=np.array([[10.5, 11.0], [11.5, 12.0], [12.5, 13.0]]),
    )

    assert np.array_equal(pairs.row_indices, np.array([0, 1, 2]))
    assert np.allclose(pairs.recorded, pairs.predicted)
    assert pairs.averaging_method == "composite-trapezoid (2 substeps)"


def test_bucket_average_ramp_uses_endpoint_trapezoid_and_drops_unknown_start() -> None:
    """Match linear bucket means exactly and omit only the unknown first interval."""
    recorded = np.array([0.5, 1.5, 2.5, 3.5])
    endpoints = np.array([1.0, 2.0, 3.0, 4.0])
    substep_endpoints = np.stack((endpoints - 0.5, endpoints), axis=1)
    pairs = build_comparison_pairs(
        recorded,
        endpoints,
        SamplingKind.BUCKET,
        substep_predictions=substep_endpoints,
    )

    assert np.array_equal(pairs.row_indices, np.array([0, 1, 2, 3]))
    assert np.allclose(pairs.recorded[1:], pairs.predicted[1:], atol=0.0)
    assert not pairs.aligned_mask[0]
    assert "row 0 omitted" in pairs.averaging_method


def test_bucket_average_clipped_ramp_uses_clipped_endpoint_values() -> None:
    """Match bucket averages across a ramp clipped at its minimum and capacity."""
    recorded = np.array([6.385255])
    endpoints = np.array([6.5])
    pairs = build_comparison_pairs(
        recorded,
        endpoints,
        SamplingKind.BUCKET,
        initial_prediction=6.139583,
        substep_predictions=np.array([[6.262393, 6.385203, 6.5, 6.5]]),
    )

    assert abs(pairs.predicted[0] - recorded[0]) == pytest.approx(0.018409, abs=2e-6)
    assert pairs.averaging_method == "composite-trapezoid (4 substeps)"


def test_bucket_alignment_runs_under_jit_vmap() -> None:
    """Keep the canonical bucket alignment traceable inside candidate scoring."""
    predictions = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    substep_predictions = jnp.array(
        [[[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]], [[3.5, 4.0], [4.5, 5.0], [5.5, 6.0]]]
    )
    initial_predictions = jnp.array([0.0, 3.0])

    def align_bucket(
        row: jax.Array, initial: jax.Array, substeps: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return align_predictions(row, SamplingKind.BUCKET, initial, substeps)

    aligned, masks = jax.jit(jax.vmap(align_bucket))(
        predictions, initial_predictions, substep_predictions
    )

    assert np.allclose(np.asarray(aligned), [[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]])
    assert np.array_equal(np.asarray(masks), [[True, True, True], [True, True, True]])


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
    pairs = build_comparison_pairs(
        np.array([2.0, 4.0, 8.0]),
        np.array([2.0, 8.0, 8.0]),
        SamplingKind.BUCKET,
        substep_predictions=np.array([[2.0], [8.0], [8.0]]),
    )
    mask = np.array([False, False, True])
    result = score_comparison_pairs(
        pairs,
        Rule1Tolerance("y", 0.0, 0.0),
        mask,
    )

    assert result.valid_count == 1
    assert result.passed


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
