"""Contract tests for dataset-backed statistical reporting."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from experiment_definition.parameter import ParameterValue
from research_analysis._reporting_warnings import (
    boundary_warning,
    insufficient_seeds_warning,
    non_normality_warning,
    variance_warning,
)
from research_analysis.comparison import BakeoffSpec
from research_analysis.dataset.loading import load_experiment_dataset
from research_analysis.dataset.types import ExperimentDataset, ExperimentDimensions, SweepAxis, SweepValueType
from research_analysis.diagnostics.bakeoff import BakeoffWarningCode, IncompleteBlocksError, IncompleteCell
from research_analysis.diagnostics.types import InsufficientDataError
from research_analysis.non_finite import NonFiniteValuesError
from research_analysis.performance import ReturnRate, StoredValue, TailMean
from research_analysis.report_plots import write_bakeoff_plots, write_slice_plot
from research_analysis.reporting import (
    HyperparameterConfigReport,
    HyperparameterDifferenceReport,
    HyperparameterSliceReport,
    bakeoff_report,
    best_hypers,
    cross_environment_hypers,
    slice_hypers,
)
from research_analysis.statistics import pointwise_tolerance_interval
from research_analysis.testing import SyntheticExperiment, SyntheticRunSpec

ExperimentSetup = SyntheticExperiment


def _add_observation(
    setup: ExperimentSetup,
    metadata: dict[str, ParameterValue],
    seed: int,
    value: float,
    *,
    ablation: str | None = None,
) -> None:
    setup.add_execution(
        [
            SyntheticRunSpec(
                seed,
                metadata,
                curve_metrics={"metric": (value,)},
                ablation=ablation,
            )
        ]
    )


def _add_curve_observation(
    setup: ExperimentSetup,
    metadata: dict[str, ParameterValue],
    seed: int,
    values: list[float],
) -> None:
    """Like _add_observation, but records one value per step instead of a single step-0 value."""
    setup.add_execution([SyntheticRunSpec(seed, metadata, curve_metrics={"metric": values})])


def _load(
    setup: ExperimentSetup,
    dimensions: ExperimentDimensions | None = None,
) -> ExperimentDataset:
    return load_experiment_dataset(setup.db_path, "test-exp", dimensions=dimensions)


def _write_scalar_values(setup: ExperimentSetup, values_by_run: dict[int, float]) -> None:
    for run_id, value in values_by_run.items():
        setup.write_run_scalars(run_id, {"metric": value})


def _add_failed_run(setup: ExperimentSetup, metadata: dict[str, ParameterValue], seed: int) -> None:
    setup.add_execution([SyntheticRunSpec(seed, metadata)], status="FAILED", record_artifacts=False)


@pytest.fixture
def temp_experiment_setup(tmp_path: Path) -> ExperimentSetup:
    """Create a synthetic experiment with the production database schemas."""
    return SyntheticExperiment(tmp_path, "test-exp")


def test_bakeoff_report_consumes_selected_dataset(temp_experiment_setup: ExperimentSetup) -> None:
    """Compare paired conditions from materialized metrics without database arguments."""
    setup = temp_experiment_setup
    for condition in ("baseline", "candidate"):
        for seed in range(4):
            _add_observation(setup, {"condition_name": condition}, seed, 100.0 + seed + (50.0 if condition == "candidate" else 0.0))

    report = bakeoff_report(_load(setup), "metric", ["baseline", "candidate"])

    diff = report.difference("baseline", "candidate").estimate
    assert diff is not None
    assert diff == pytest.approx(-50.0)



def test_a_crashed_seed_fails_the_bakeoff_naming_the_cell_and_its_outcome(temp_experiment_setup: ExperimentSetup) -> None:
    """Under missingness='error' a failed seed is not dropped: the error names the cell, seed, and why it is missing."""
    setup = temp_experiment_setup
    for seed in range(5):
        _add_observation(setup, {"condition_name": "b"}, seed, float(seed))
    for seed in range(4):
        _add_observation(setup, {"condition_name": "a"}, seed, float(seed))
    _add_failed_run(setup, {"condition_name": "a"}, 4)
    dataset = load_experiment_dataset(setup.db_path, "test-exp", partial=True)

    with pytest.raises(IncompleteBlocksError, match="complete_case") as raised:
        bakeoff_report(dataset, "metric", ["a", "b"])

    assert raised.value.cells == (IncompleteCell("a", "", (4,), failed=1, pending=0, excluded=0),)

def test_bakeoff_report_honors_missingness_policy(temp_experiment_setup: ExperimentSetup) -> None:
    """Reject an incomplete block under missingness='error' unless complete_case is explicit."""
    setup = temp_experiment_setup
    for condition, seeds in (("a", (0, 1, 2, 4)), ("b", (0, 1, 2, 3))):
        for seed in seeds:
            _add_observation(setup, {"condition_name": condition}, seed, float(seed))
    dataset = _load(setup)

    with pytest.raises(IncompleteBlocksError):
        bakeoff_report(dataset, "metric", ["a", "b"])

    # complete_case no longer raises -- it pairs down to the shared seeds {0, 1, 2}
    # for the comparison itself, though cells still report each condition's
    # own raw seed count (4), not the paired subset used by the statistical test.
    report = bakeoff_report(
        dataset,
        "metric",
        ["a", "b"],
        spec=BakeoffSpec(missingness="complete_case", n_resamples=64),
    )
    assert report.cells["a"][""].n == 4
    assert report.cells["b"][""].n == 4


def test_best_hypers_consumes_declared_sweep_axes(temp_experiment_setup: ExperimentSetup) -> None:
    """Find the best declared sweep value using final values from the dataset metrics table."""
    setup = temp_experiment_setup
    for learning_rate, score in (("low", 1.0), ("high", 3.0)):
        for seed in range(3):
            _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, score + seed)
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    report = best_hypers(dataset, "metric")

    assert isinstance(report, HyperparameterConfigReport)
    assert report.winning_config == {"learning_rate": "high"}
    assert report.raw_mean == pytest.approx(4.0)


def test_best_hypers_rejects_undeclared_group_axes(temp_experiment_setup: ExperimentSetup) -> None:
    """Require grouping keys to be declared typed sweep axes in the dataset."""
    setup = temp_experiment_setup
    for seed in range(3):
        _add_observation(
            setup,
            {"condition_name": "baseline", "learning_rate": "low", "task": "cartpole"},
            seed,
            float(seed),
        )
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    with pytest.raises(ValueError, match="declared typed sweep axes"):
        best_hypers(dataset, "metric", group_by=["task"])


def test_best_hypers_optimizes_jointly_over_multiple_axes(temp_experiment_setup: ExperimentSetup) -> None:
    """A grid champion is the best joint combination, not a per-axis marginal pick."""
    setup = temp_experiment_setup
    combos = {("low", 1): 4.0, ("low", 2): 2.0, ("high", 1): 3.0, ("high", 2): 5.0}
    for (learning_rate, eta), value in combos.items():
        for seed in range(3):
            _add_observation(
                setup,
                {"condition_name": "baseline", "learning_rate": learning_rate, "eta": eta},
                seed,
                value,
            )
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(
                SweepAxis("learning_rate", SweepValueType.STRING),
                SweepAxis("eta", SweepValueType.INTEGER),
            )
        ),
    )

    report = best_hypers(dataset, "metric")

    assert report.winning_config == {"learning_rate": "high", "eta": 2}
    assert report.raw_mean == pytest.approx(5.0)


def test_best_hypers_higher_is_better_false_finds_the_minimizer(temp_experiment_setup: ExperimentSetup) -> None:
    """For an error-like metric, the champion is the lowest raw mean, reported in its own units."""
    setup = temp_experiment_setup
    for learning_rate, score in (("low", 1.0), ("high", 3.0)):
        for seed in range(3):
            _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, score + seed)
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    report = best_hypers(dataset, "metric", higher_is_better=False)

    assert report.winning_config == {"learning_rate": "low"}
    assert report.raw_mean == pytest.approx(2.0)
    ci_low, ci_high = report.estimate_ci
    assert ci_low <= report.corrected_mean <= ci_high


def test_slice_hypers_pins_champion_config_while_varying_one_axis(
    temp_experiment_setup: ExperimentSetup,
) -> None:
    """The best-achievable curve re-optimizes lr per eta; the slice curve pins lr at the champion's value."""
    setup = temp_experiment_setup
    combos = {("low", 1): 4.0, ("low", 2): 2.0, ("high", 1): 3.0, ("high", 2): 5.0}
    for (learning_rate, eta), value in combos.items():
        for seed in range(3):
            _add_observation(
                setup,
                {"condition_name": "baseline", "learning_rate": learning_rate, "eta": eta},
                seed,
                value,
            )
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(
                SweepAxis("learning_rate", SweepValueType.STRING),
                SweepAxis("eta", SweepValueType.INTEGER),
            )
        ),
    )

    report = slice_hypers(dataset, "metric", vary="eta")

    assert isinstance(report, HyperparameterSliceReport)
    assert report.values == [1, 2]
    assert report.best_performance == pytest.approx([4.0, 5.0])
    assert report.slice_performance == pytest.approx([3.0, 5.0])



def test_slice_plot_is_written_only_under_the_given_directory(tmp_path: Path) -> None:
    """Sensitivity figures land in the caller's output directory, never a cwd-relative tree."""
    report = HyperparameterSliceReport(vary="eta", values=[1, 2], best_performance=[4.0, 5.0], slice_performance=[3.0, None])

    path = write_slice_plot(report, tmp_path, "group a")

    assert path.parent == tmp_path
    assert path.exists()

def test_slice_hypers_plots_selection_corrected_best_values(temp_experiment_setup: ExperimentSetup) -> None:
    """The best-achievable curve carries each value's corrected champion, not the raw maximum over noise."""
    setup = temp_experiment_setup
    noise = np.random.default_rng(0)
    for learning_rate in ("low", "high"):
        for eta in (1, 2):
            for seed in range(5):
                metadata: dict[str, ParameterValue] = {"condition_name": "baseline", "learning_rate": learning_rate, "eta": eta}
                _add_observation(setup, metadata, seed, noise.normal())
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING), SweepAxis("eta", SweepValueType.INTEGER))
        ),
    )

    report = slice_hypers(dataset, "metric", vary="eta", n_resamples=256)
    profiles = best_hypers(dataset, "metric", group_by=["eta"], n_resamples=256)

    assert report.best_performance == pytest.approx([profiles[(1,)].corrected_mean, profiles[(2,)].corrected_mean])
    assert report.best_performance != pytest.approx([profiles[(1,)].raw_mean, profiles[(2,)].raw_mean])


def test_slice_hypers_leaves_an_unrun_pinned_value_empty(temp_experiment_setup: ExperimentSetup) -> None:
    """A pinned configuration never run at some value shows no slice value rather than a borrowed best one."""
    setup = temp_experiment_setup
    combos = {("low", 1): 10.0, ("mid", 1): 1.0, ("high", 1): 1.0, ("mid", 2): 2.0, ("high", 2): 3.0}
    for (learning_rate, eta), value in combos.items():
        for seed in range(3):
            _add_observation(
                setup, {"condition_name": "baseline", "learning_rate": learning_rate, "eta": eta}, seed, value
            )
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING), SweepAxis("eta", SweepValueType.INTEGER))
        ),
    )

    report = slice_hypers(dataset, "metric", vary="eta", n_resamples=64)

    assert report.values == [1, 2]
    assert report.slice_performance == [pytest.approx(10.0), None]


def test_slice_hypers_profiles_the_only_swept_axis(temp_experiment_setup: ExperimentSetup) -> None:
    """With one swept axis, each profile point is that configuration alone: nothing is left to select over."""
    setup = temp_experiment_setup
    for learning_rate, base in (("low", 1.0), ("high", 5.0)):
        for seed in range(3):
            _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, base + seed)
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    report = slice_hypers(dataset, "metric", vary="learning_rate", n_resamples=64)
    profiles = best_hypers(dataset, "metric", group_by=["learning_rate"], n_resamples=64)

    assert sorted(report.values) == ["high", "low"]
    assert profiles[("low",)].winning_config == {}
    assert profiles[("low",)].raw_mean == pytest.approx(2.0)
    assert profiles[("high",)].raw_mean == pytest.approx(6.0)


def test_best_hypers_needs_something_to_optimize_or_group(temp_experiment_setup: ExperimentSetup) -> None:
    """Without a swept axis or a group, there is nothing to report."""
    setup = temp_experiment_setup
    for seed in range(3):
        _add_observation(setup, {"condition_name": "baseline"}, seed, float(seed))
    dataset = _load(setup, ExperimentDimensions())

    with pytest.raises(ValueError, match="need at least one swept hyperparameter"):
        best_hypers(dataset, "metric")


def test_slice_hypers_rejects_varying_a_grouped_axis(temp_experiment_setup: ExperimentSetup) -> None:
    """vary and group_by must name disjoint axes."""
    setup = temp_experiment_setup
    for seed in range(3):
        _add_observation(
            setup,
            {"condition_name": "baseline", "learning_rate": "low", "eta": 1},
            seed,
            float(seed),
        )
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(
                SweepAxis("learning_rate", SweepValueType.STRING),
                SweepAxis("eta", SweepValueType.INTEGER),
            )
        ),
    )

    with pytest.raises(ValueError, match="cannot be both varied and grouped by"):
        slice_hypers(dataset, "metric", vary="eta", group_by=["eta"])


class TestBoundaryWarning:
    """Champion hyperparameters at the edge of their swept grid, still trending toward it."""

    LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]

    def test_flags_a_champion_still_climbing_at_the_upper_edge(self) -> None:
        """Monotonically improving all the way to the top of the grid."""
        report = self._slice(self.LRS, [-151.8, -143.3, -141.3, -140.3, -138.9])
        warning = boundary_warning(report, condition="sac")
        assert warning is not None
        assert warning.code == BakeoffWarningCode.HYPERPARAMETER_AT_BOUNDARY
        assert warning.condition == "sac"

    def test_does_not_flag_an_interior_peak(self) -> None:
        """Peaks in the middle of the grid and declines toward the upper edge."""
        report = self._slice(self.LRS, [-193.1, -144.9, -143.4, -144.8, -160.1])
        assert boundary_warning(report, condition="gi_sac") is None

    def test_does_not_flag_a_flat_champion(self) -> None:
        """A tie/plateau at the max is not a boundary concern -- argmax picks the first."""
        report = self._slice(self.LRS, [-6.1, -0.8, -0.8, -0.8, -0.8])
        assert boundary_warning(report) is None

    def test_flags_a_champion_still_climbing_at_the_lower_edge(self) -> None:
        """Mirrors the upper-edge case in the other direction."""
        report = self._slice(self.LRS, [-138.9, -140.3, -141.3, -143.3, -151.8])
        warning = boundary_warning(report)
        assert warning is not None
        assert "3e-05" in warning.message

    def test_respects_higher_is_better_false(self) -> None:
        """A minimizer whose champion is at the edge and still descending is flagged the same way."""
        report = self._slice(self.LRS, [151.8, 143.3, 141.3, 140.3, 138.9])
        warning = boundary_warning(report, higher_is_better=False)
        assert warning is not None

    def test_no_warning_for_a_single_swept_value(self) -> None:
        report = self._slice([3e-4], [-140.0])
        assert boundary_warning(report) is None

    @staticmethod
    def _slice(values: list[float], performance: list[float]) -> HyperparameterSliceReport:
        return HyperparameterSliceReport(
            vary="learning_rate", values=values, best_performance=performance, slice_performance=performance
        )


class TestNonNormalityWarning:
    """Informational Shapiro-Wilk check; never gates which test runs (ADR-010)."""

    def test_flags_a_heavily_skewed_sample(self) -> None:
        values = [0.0] * 29 + [1000.0]
        warning = non_normality_warning(values, condition="sac_rc")
        assert warning is not None
        assert warning.code == BakeoffWarningCode.NON_NORMAL_DISTRIBUTION
        assert warning.condition == "sac_rc"

    def test_does_not_flag_a_normal_sample(self) -> None:
        rng = np.random.default_rng(0)
        values = rng.normal(size=30)
        assert non_normality_warning(values) is None

    def test_no_warning_below_the_minimum_sample_size(self) -> None:
        assert non_normality_warning([1.0, 2.0]) is None


def _config_report(*, normalized_selection_entropy: float = 0.0) -> HyperparameterConfigReport:
    return HyperparameterConfigReport(
        winning_config={"learning_rate": 3e-4},
        raw_mean=1.0,
        corrected_mean=1.0,
        maximization_bias=0.0,
        estimate_ci=(0.5, 1.5),
        normalized_selection_entropy=normalized_selection_entropy,
    )


class TestInsufficientSeedsWarning:
    def test_flags_too_few_raw_seeds(self) -> None:
        warning = insufficient_seeds_warning(_config_report(), 3, condition="gi_sac", min_seeds=5)
        assert warning is not None
        assert warning.code == BakeoffWarningCode.INSUFFICIENT_SEEDS
        assert warning.condition == "gi_sac"

    def test_flags_unstable_selection_despite_enough_seeds(self) -> None:
        warning = insufficient_seeds_warning(_config_report(normalized_selection_entropy=0.9), 10, min_seeds=5)
        assert warning is not None
        assert warning.code == BakeoffWarningCode.INSUFFICIENT_SEEDS

    def test_no_warning_with_enough_stable_seeds(self) -> None:
        warning = insufficient_seeds_warning(_config_report(normalized_selection_entropy=0.1), 10, min_seeds=5)
        assert warning is None


class TestVarianceWarning:
    def test_flags_zero_variance(self) -> None:
        warning = variance_warning([1.0, 1.0, 1.0], condition="sac")
        assert warning is not None
        assert warning.code == BakeoffWarningCode.ZERO_VARIANCE

    def test_no_zero_variance_warning_for_a_single_run(self) -> None:
        """One run has no spread to measure, so it is not evidence of a fixed seed or saturated metric."""
        assert variance_warning([1.0], condition="sac") is None

    def test_no_warning_for_ordinary_variance(self) -> None:
        warning = variance_warning([98.0, 100.0, 102.0])
        assert warning is None


def _add_arm_observation(setup: ExperimentSetup, algorithm: str, learning_rate: str, seed: int, value: float) -> None:
    _add_observation(setup, {"condition_name": algorithm, "algorithm": algorithm, "learning_rate": learning_rate}, seed, value)


def test_best_hypers_groups_by_the_condition_dimension(temp_experiment_setup: ExperimentSetup) -> None:
    """group_by can name the dataset's condition dimension, not just declared sweep axes."""
    setup = temp_experiment_setup
    for algorithm, base in (("shared", 1.0), ("adversarial", 3.0)):
        for learning_rate, offset in (("low", 0.0), ("high", 1.0)):
            for seed in range(3):
                _add_observation(setup, {"algorithm": algorithm, "learning_rate": learning_rate}, seed, base + offset + seed)
    dataset = _load(
        setup,
        ExperimentDimensions(condition="algorithm", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)),
    )

    reports = best_hypers(dataset, "metric", group_by=["algorithm"])

    assert reports[("shared",)].winning_config == {"learning_rate": "high"}
    assert reports[("shared",)].raw_mean == pytest.approx(3.0)
    assert reports[("adversarial",)].winning_config == {"learning_rate": "high"}
    assert reports[("adversarial",)].raw_mean == pytest.approx(5.0)


def test_best_hypers_groups_by_the_environment_dimension(temp_experiment_setup: ExperimentSetup) -> None:
    """group_by can name the environment dimension, so each environment gets its own champion."""
    setup = temp_experiment_setup
    for environment, best in (("cartpole", "low"), ("mountaincar", "high")):
        for learning_rate in ("low", "high"):
            for seed in range(3):
                value = (2.0 if learning_rate == best else 0.0) + seed
                _add_observation(setup, {"algorithm": "dqn", "env_source": environment, "learning_rate": learning_rate}, seed, value)
    dataset = _load(
        setup,
        ExperimentDimensions(
            condition="algorithm", environment="env_source", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)
        ),
    )

    reports = best_hypers(dataset, "metric", group_by=["algorithm", "env_source"])

    assert reports[("dqn", "cartpole")].winning_config == {"learning_rate": "low"}
    assert reports[("dqn", "mountaincar")].winning_config == {"learning_rate": "high"}


def test_best_hypers_difference_pairs_by_seed_across_two_groups(temp_experiment_setup: ExperimentSetup) -> None:
    """The paired difference compares each arm's own champion, correlated by shared seed."""
    setup = temp_experiment_setup
    arm_a = {("low",): (1.0, 2.0, 3.0), ("high",): (4.0, 5.0, 6.0)}
    arm_b = {("low",): (1.0, 1.0, 1.0), ("high",): (2.0, 2.0, 2.0)}
    for (learning_rate,), values in arm_a.items():
        for seed, value in enumerate(values):
            _add_arm_observation(setup, "a", learning_rate, seed, value)
    for (learning_rate,), values in arm_b.items():
        for seed, value in enumerate(values):
            _add_arm_observation(setup, "b", learning_rate, seed, value)
    dataset = _load(
        setup,
        ExperimentDimensions(sweep_axes=(SweepAxis("algorithm", SweepValueType.STRING), SweepAxis("learning_rate", SweepValueType.STRING))),
    )

    report = best_hypers(dataset, "metric", group_by=["algorithm"], difference_between=("a", "b"))

    assert isinstance(report, HyperparameterDifferenceReport)
    assert report.minuend_config == {"learning_rate": "high"}
    assert report.subtrahend_config == {"learning_rate": "high"}
    assert report.mean_diff > 0
    ci_low, ci_high = report.estimate_ci
    assert ci_low <= report.mean_diff <= ci_high


def test_best_hypers_difference_higher_is_better_false_finds_minimizers(
    temp_experiment_setup: ExperimentSetup,
) -> None:
    """For an error-like metric, each side's champion is its own minimizer, in original units."""
    setup = temp_experiment_setup
    arm_a = {("low",): (1.0, 2.0, 3.0), ("high",): (4.0, 5.0, 6.0)}
    arm_b = {("low",): (1.0, 1.0, 1.0), ("high",): (2.0, 2.0, 2.0)}
    for (learning_rate,), values in arm_a.items():
        for seed, value in enumerate(values):
            _add_arm_observation(setup, "a", learning_rate, seed, value)
    for (learning_rate,), values in arm_b.items():
        for seed, value in enumerate(values):
            _add_arm_observation(setup, "b", learning_rate, seed, value)
    dataset = _load(
        setup,
        ExperimentDimensions(sweep_axes=(SweepAxis("algorithm", SweepValueType.STRING), SweepAxis("learning_rate", SweepValueType.STRING))),
    )

    report = best_hypers(
        dataset, "metric", group_by=["algorithm"], difference_between=("a", "b"), higher_is_better=False
    )

    assert isinstance(report, HyperparameterDifferenceReport)
    assert report.minuend_config == {"learning_rate": "low"}
    assert report.subtrahend_config == {"learning_rate": "low"}
    assert report.mean_diff == pytest.approx(1.0, abs=0.5)
    ci_low, ci_high = report.estimate_ci
    assert ci_low <= report.mean_diff <= ci_high


def test_best_hypers_difference_requires_a_single_group_axis(temp_experiment_setup: ExperimentSetup) -> None:
    """difference_between only makes sense against exactly one group_by axis."""
    setup = temp_experiment_setup
    for seed in range(3):
        _add_observation(
            setup,
            {"condition_name": "baseline", "algorithm": "a", "learning_rate": "low", "eta": 1},
            seed,
            float(seed),
        )
    dataset = _load(
        setup,
        ExperimentDimensions(
            sweep_axes=(
                SweepAxis("algorithm", SweepValueType.STRING),
                SweepAxis("learning_rate", SweepValueType.STRING),
                SweepAxis("eta", SweepValueType.INTEGER),
            )
        ),
    )

    with pytest.raises(ValueError, match="difference_between requires group_by to name exactly one axis"):
        best_hypers(dataset, "metric", group_by=["algorithm", "learning_rate"], difference_between=("a", "b"))


def test_bakeoff_report_consumes_canonical_environment_dimension(temp_experiment_setup: ExperimentSetup) -> None:
    """Compare algorithms and environments using canonical dataset dimensions, block_by=[env_source]."""
    setup = temp_experiment_setup
    algorithms = ["ppo", "sac", "td3"]
    environments = ["cartpole", "mountaincar"]
    for algorithm in algorithms:
        for environment in environments:
            for seed in range(3):
                _add_observation(setup, {"algorithm": algorithm, "env_source": environment}, seed, float(seed))
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(
        dataset,
        "metric",
        algorithms,
        block_by=["env_name"],
    )

    assert report.conditions == algorithms
    assert sorted(report.blocks) == sorted(environments)


def test_bakeoff_report_retains_blockwise_missingness(temp_experiment_setup: ExperimentSetup) -> None:
    """Keep incomplete environment-seed blocks for block-stratified inference."""
    setup = temp_experiment_setup
    algorithms = ["ppo", "sac", "td3"]
    for seed in range(3):
        for index, algorithm in enumerate(algorithms):
            _add_observation(setup, {"algorithm": algorithm, "env_source": "cartpole"}, seed, float(seed + index))
    for algorithm, seed in (("ppo", 3), ("sac", 3)):
        _add_observation(setup, {"algorithm": algorithm, "env_source": "cartpole"}, seed, float(seed))
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(
        dataset,
        "metric",
        algorithms,
        block_by=["env_name"],
    )

    assert report.omnibus is not None
    assert report.omnibus.assumptions["has_missing"] is True


def test_bakeoff_report_cells_respect_a_median_estimand(temp_experiment_setup: ExperimentSetup) -> None:
    """An outlier seed must not drag the reported score when the spec asks for a median."""
    setup = temp_experiment_setup
    algorithms = ["ppo", "sac", "td3"]
    values = [1.0, 1.0, 1.0, 1.0, 100.0]
    for algorithm in algorithms:
        for seed, value in enumerate(values):
            _add_observation(setup, {"algorithm": algorithm, "env_source": "cartpole"}, seed, value)
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(
        dataset,
        "metric",
        algorithms,
        block_by=["env_name"],
        spec=BakeoffSpec(estimand="median", missingness="blockwise"),
    )

    assert report.cells["ppo"]["cartpole"].estimate == pytest.approx(1.0)


def test_bakeoff_report_accepts_two_conditions(temp_experiment_setup: ExperimentSetup) -> None:
    """The omnibus test and Holm correction both degenerate correctly at n=2."""
    setup = temp_experiment_setup
    algorithms = ["ppo", "sac"]
    for algorithm in algorithms:
        for seed in range(3):
            _add_observation(setup, {"algorithm": algorithm, "env_source": "cartpole"}, seed, float(seed))
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(
        dataset,
        "metric",
        algorithms,
        block_by=["env_name"],
    )

    assert report.conditions == algorithms
    assert report.difference("ppo", "sac", "cartpole").p_value == report.difference("sac", "ppo", "cartpole").p_value


def test_bakeoff_report_reports_a_signed_difference_and_ci_per_pair(temp_experiment_setup: ExperimentSetup) -> None:
    """Differences must read antisymmetrically and carry a magnitude, not just a p-value."""
    setup = temp_experiment_setup
    for algorithm, base in (("ppo", 5.0), ("sac", 3.0)):
        for seed in range(6):
            _add_observation(setup, {"algorithm": algorithm, "env_source": "cartpole"}, seed, base + seed * 0.01)
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(
        dataset,
        "metric",
        ["ppo", "sac"],
        block_by=["env_name"],
    )

    assert report.difference("ppo", "sac", "cartpole").estimate == pytest.approx(2.0)
    assert report.difference("sac", "ppo", "cartpole").estimate == pytest.approx(-2.0)
    ppo_ci = report.difference("ppo", "sac", "cartpole").ci
    sac_ci = report.difference("sac", "ppo", "cartpole").ci
    assert ppo_ci is not None
    assert sac_ci is not None
    assert sac_ci[0] == pytest.approx(-ppo_ci[1])
    assert sac_ci[1] == pytest.approx(-ppo_ci[0])


def test_bakeoff_report_compares_environments_block_by_block(temp_experiment_setup: ExperimentSetup) -> None:
    """Raw scores from different environments are never pooled: each block gets its own difference."""
    setup = temp_experiment_setup
    for environment, gap in (("cartpole", 5.0), ("mountaincar", -100.0)):
        for seed in range(3):
            _add_observation(setup, {"algorithm": "ppo", "env_source": environment}, seed, gap + seed * 0.1)
            _add_observation(setup, {"algorithm": "sac", "env_source": environment}, seed, 0.0)
    dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

    report = bakeoff_report(dataset, "metric", ["ppo", "sac"], block_by=["env_name"], spec=BakeoffSpec(n_resamples=50))

    assert report.difference("ppo", "sac", "cartpole").estimate == pytest.approx(5.1)
    assert report.difference("ppo", "sac", "mountaincar").estimate == pytest.approx(-99.9)
    assert report.family_size == 2


class TestBakeoffReport:
    """The consolidated champion-selection + comparison + warnings entry point."""

    def test_rejects_a_single_condition(self, temp_experiment_setup: ExperimentSetup) -> None:
        setup = temp_experiment_setup
        _add_curve_observation(setup, {"condition_name": "a"}, 0, [1.0, 1.0, 1.0])
        dataset = _load(setup)

        with pytest.raises(ValueError, match="at least 2 conditions"):
            bakeoff_report(dataset, "metric", ["a"])

    def test_no_blocking_no_selection_mirrors_a_plain_pairwise_comparison(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        setup = temp_experiment_setup
        for condition, base in (("a", 5.0), ("b", 3.0)):
            for seed in range(6):
                _add_curve_observation(setup, {"condition_name": condition}, seed, [base, base, base])
        dataset = _load(setup)

        report = bakeoff_report(dataset, "metric", ["a", "b"])

        assert report.champions is None
        assert report.cells["a"][""].n == 6
        assert report.cells["a"][""].estimate == pytest.approx(5.0)
        assert report.cells["b"][""].estimate == pytest.approx(3.0)

    def test_champion_selection_picks_the_right_config_per_condition_and_block(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """a's champion is low; b's champion is high; both must hold in both blocks."""
        setup = temp_experiment_setup
        for condition in ("a", "b"):
            for env in ("e1", "e2"):
                for learning_rate, bonus in (("low", 0.0), ("high", 2.0 if condition == "b" else -10.0)):
                    for seed in range(6):
                        base = {"a": 5.0, "b": 3.0}[condition]
                        _add_curve_observation(
                            setup,
                            {"condition_name": condition, "env_name": env, "learning_rate": learning_rate},
                            seed,
                            [base + bonus] * 3,
                        )
        dataset = _load(
            setup,
            ExperimentDimensions(environment="env_name", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)),
        )

        report = bakeoff_report(
            dataset,
            "metric",
            ["a", "b"],
            select_champion_over=["learning_rate"],
            block_by=["env_name"],
        )

        assert report.champions is not None
        assert report.champions["e1"]["a"].winning_config == {"learning_rate": "low"}
        assert report.champions["e1"]["b"].winning_config == {"learning_rate": "high"}
        assert report.champions["e2"]["a"].winning_config == {"learning_rate": "low"}
        assert report.champions["e2"]["b"].winning_config == {"learning_rate": "high"}

    def test_select_champion_over_must_match_the_declared_sweep_axes(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        setup = temp_experiment_setup
        for condition in ("a", "b"):
            _add_curve_observation(
                setup, {"condition_name": condition, "learning_rate": "low"}, 0, [1.0, 1.0, 1.0]
            )
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

        with pytest.raises(ValueError, match="select_champion_over must name exactly"):
            bakeoff_report(dataset, "metric", ["a", "b"], select_champion_over=["not_a_real_axis"])

    def test_flags_a_boundary_champion_on_a_coarse_grid(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Only two swept values: whichever wins is necessarily at an edge of the grid."""
        dataset = self._two_value_sweep(temp_experiment_setup, (1e-4, 1e-2), SweepValueType.FLOAT)

        report = bakeoff_report(
            dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"]
        )

        boundary_warnings = [w for w in report.warnings if w.code == BakeoffWarningCode.HYPERPARAMETER_AT_BOUNDARY]
        assert any(w.condition == "a" for w in boundary_warnings)

    def test_never_flags_a_boundary_on_an_unordered_axis(self, temp_experiment_setup: ExperimentSetup) -> None:
        """String values have no grid edge; sorting them alphabetically would invent one."""
        dataset = self._two_value_sweep(temp_experiment_setup, ("low", "high"), SweepValueType.STRING)

        report = bakeoff_report(
            dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"]
        )

        assert not [w for w in report.warnings if w.code == BakeoffWarningCode.HYPERPARAMETER_AT_BOUNDARY]

    @staticmethod
    def _two_value_sweep(
        setup: ExperimentSetup, values: tuple[ParameterValue, ParameterValue], value_type: SweepValueType
    ) -> ExperimentDataset:
        for learning_rate, value in zip(values, (1.0, 5.0), strict=True):
            for seed in range(6):
                _add_curve_observation(
                    setup, {"condition_name": "a", "learning_rate": learning_rate}, seed, [value] * 3
                )
        for learning_rate in values:
            for seed in range(6):
                _add_curve_observation(setup, {"condition_name": "b", "learning_rate": learning_rate}, seed, [1.0, 1.0, 1.0])
        return _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", value_type),)))


class TestNonFiniteChampionInputs:
    def test_bakeoff_rejects_a_diverged_run_instead_of_treating_it_as_missing(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """A NaN final score is an outcome; the bakeoff must not read it as a missing cell."""
        setup = temp_experiment_setup
        for condition in ("a", "b"):
            for seed in range(4):
                value = float("nan") if (condition, seed) == ("b", 2) else float(seed)
                _add_observation(setup, {"condition_name": condition}, seed, value)

        with pytest.raises(NonFiniteValuesError) as error:
            bakeoff_report(_load(setup), "metric", ["a", "b"])

        assert error.value.offenders.select(["condition_name", "seed"]).to_dicts() == [{"condition_name": "b", "seed": 2}]

    def test_best_hypers_rejects_a_diverged_run(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Champion selection must not rank configurations on NaN scores."""
        setup = temp_experiment_setup
        for learning_rate in ("low", "high"):
            for seed in range(3):
                value = float("-inf") if (learning_rate, seed) == ("high", 1) else 1.0
                _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, value)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

        with pytest.raises(NonFiniteValuesError, match="'metric' run scores"):
            best_hypers(dataset, "metric")


class TestDuplicateSeedObservations:
    def test_best_hypers_rejects_runs_pooled_across_ablations(self, temp_experiment_setup: ExperimentSetup) -> None:
        """An ablated and a base run of one configuration and seed must not silently overwrite each other."""
        setup = temp_experiment_setup
        for learning_rate in ("low", "high"):
            for seed in range(3):
                _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, 1.0)
        _add_observation(setup, {"condition_name": "baseline", "learning_rate": "low"}, 0, 9.0, ablation="no_target")
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

        with pytest.raises(ValueError, match=r"'learning_rate': 'low'\} has more than one run for seed 0"):
            best_hypers(dataset, "metric")


    def test_bakeoff_rejects_runs_pooled_across_ablations(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A base run and its ablation must not overwrite each other as one paired observation."""
        setup = temp_experiment_setup
        for condition in ("a", "b"):
            for seed in range(3):
                _add_observation(setup, {"condition_name": condition}, seed, float(seed))
        _add_observation(setup, {"condition_name": "a"}, 1, 9.0, ablation="no_target")

        with pytest.raises(ValueError, match="condition 'a' in block '' has more than one run for seed 1"):
            bakeoff_report(_load(setup), "metric", ["a", "b"])


class TestUnpairedRunReporting:
    def test_best_hypers_lists_runs_whose_seed_is_not_shared_by_every_configuration(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """A run with a seed missing from another configuration is excluded from the matrix and reported."""
        setup = temp_experiment_setup
        for learning_rate in ("low", "high"):
            for seed in range(3):
                _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, float(seed))
        _add_observation(setup, {"condition_name": "baseline", "learning_rate": "high"}, 7, 5.0)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))
        seed_seven_run = dataset.runs.filter(pl.col("seed") == 7)["run_id"].to_list()

        report = best_hypers(dataset, "metric", n_resamples=64)

        assert isinstance(report, HyperparameterConfigReport)
        assert list(report.unpaired_run_ids) == seed_seven_run

    def test_best_hypers_difference_lists_runs_outside_the_shared_seeds(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """Seeds seen by only one compared group are reported rather than silently narrowed away."""
        setup = temp_experiment_setup
        for algorithm, seeds in (("a", range(4)), ("b", range(3))):
            for learning_rate in ("low", "high"):
                for seed in seeds:
                    _add_arm_observation(setup, algorithm, learning_rate, seed, float(seed))
        dataset = _load(
            setup,
            ExperimentDimensions(
                condition="algorithm", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)
            ),
        )
        seed_three_runs = sorted(dataset.runs.filter(pl.col("seed") == 3)["run_id"].to_list())

        report = best_hypers(
            dataset, "metric", group_by=["algorithm"], difference_between=("a", "b"), n_resamples=64
        )

        assert list(report.unpaired_run_ids) == seed_three_runs

    def test_raw_champion_is_measured_on_the_same_paired_seeds_as_the_correction(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """An unpaired lucky run must not inflate the raw mean, or maximization bias compares two samples."""
        setup = temp_experiment_setup
        for learning_rate, value in (("low", 1.0), ("high", 2.0)):
            for seed in range(3):
                _add_observation(setup, {"condition_name": "baseline", "learning_rate": learning_rate}, seed, value)
        _add_observation(setup, {"condition_name": "baseline", "learning_rate": "low"}, 7, 100.0)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

        report = best_hypers(dataset, "metric", n_resamples=64)

        assert report.winning_config == {"learning_rate": "high"}
        assert report.raw_mean == pytest.approx(2.0)
        assert report.maximization_bias == pytest.approx(0.0)


class TestDeclaredMeasure:
    @staticmethod
    def _early_and_late_learners(setup: ExperimentSetup) -> ExperimentDataset:
        for seed in range(3):
            _add_curve_observation(setup, {"condition_name": "a", "learning_rate": "early"}, seed, [9.0, 1.0])
            _add_curve_observation(setup, {"condition_name": "a", "learning_rate": "late"}, seed, [0.0, 4.0])
        return _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    def test_best_hypers_selects_on_the_declared_measure(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The champion depends on the estimand: final value favors the late learner, return rate the early one."""
        dataset = self._early_and_late_learners(temp_experiment_setup)

        final = best_hypers(dataset, "metric", n_resamples=200)
        rate = best_hypers(dataset, "metric", n_resamples=200, measure=ReturnRate())

        assert final.winning_config == {"learning_rate": "late"}
        assert rate.winning_config == {"learning_rate": "early"}
        assert rate.raw_mean == pytest.approx(5.0)
        assert rate.measure == ReturnRate()

    def test_bakeoff_scores_runs_with_the_declared_measure(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Cell estimates summarize each run's tail window, and the report records that measure."""
        setup = temp_experiment_setup
        for seed in range(3):
            _add_curve_observation(setup, {"condition_name": "a"}, seed, [0.0, 2.0, 4.0, 6.0])
            _add_curve_observation(setup, {"condition_name": "b"}, seed, [1.0, 1.0, 1.0, 1.0])

        report = bakeoff_report(_load(setup), "metric", ["a", "b"], measure=TailMean(0.5))

        assert report.measure == TailMean(0.5)
        assert report.cells["a"][""].estimate == pytest.approx(5.0)

    def test_best_hypers_reads_stored_run_values(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The stored-value measure selects a champion from run scalars.

        Curve values deliberately favor the other configuration.
        """
        setup = temp_experiment_setup
        for learning_rate, value in (("low", 20.0), ("high", 0.0)):
            for seed in range(3):
                _add_observation(
                    setup,
                    {"condition_name": "baseline", "learning_rate": learning_rate},
                    seed,
                    value + seed,
                )
        dimensions = ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),))
        dataset = _load(setup, dimensions)
        values_by_run = {
            run_id: (seed if learning_rate == "low" else 20.0 + seed)
            for learning_rate, seed, run_id in dataset.runs.select("learning_rate", "seed", "run_id").iter_rows()
        }
        _write_scalar_values(setup, values_by_run)

        report = best_hypers(
            _load(setup, dimensions), "metric", n_resamples=64, measure=StoredValue()
        )

        assert report.winning_config == {"learning_rate": "high"}
        assert report.raw_mean == pytest.approx(21.0)
        assert report.measure == StoredValue()

    def test_bakeoff_reads_stored_run_values(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The stored-value measure scores conditions from scalar rows.

        Curve values deliberately reverse the observed condition ordering.
        """
        setup = temp_experiment_setup
        for condition, value in (("a", 0.0), ("b", 10.0)):
            for seed in range(3):
                _add_observation(setup, {"condition_name": condition}, seed, value + seed)
        dataset = _load(setup)
        values_by_run = {
            run_id: (20.0 + seed if condition == "a" else float(seed))
            for condition, seed, run_id in dataset.runs.select("condition_name", "seed", "run_id").iter_rows()
        }
        _write_scalar_values(setup, values_by_run)

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b"], measure=StoredValue()
        )

        assert report.cells["a"][""].estimate == pytest.approx(21.0)
        assert report.measure == StoredValue()


class TestBakeoffCells:
    def test_cells_report_estimate_interval_and_spread_but_no_variance(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """Each cell carries its estimand with a labelled percentile CI and SD for variability."""
        setup = temp_experiment_setup
        for seed, (value_a, value_b) in enumerate([(1.0, 0.0), (2.0, 0.5), (4.0, 1.0), (8.0, 1.5)]):
            _add_observation(setup, {"condition_name": "a"}, seed, value_a)
            _add_observation(setup, {"condition_name": "b"}, seed, value_b)

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b"], spec=BakeoffSpec(estimand="median", n_resamples=200)
        )

        cell = report.cells["a"][""]
        assert cell.n == 4
        assert cell.estimate == pytest.approx(3.0)
        assert cell.sd == pytest.approx(np.std([1.0, 2.0, 4.0, 8.0], ddof=1))
        assert cell.confidence == pytest.approx(0.95)
        assert cell.ci is not None and 1.0 <= cell.ci[0] <= cell.ci[1] <= 8.0

    def test_a_single_run_cell_has_no_interval_or_spread(self, temp_experiment_setup: ExperimentSetup) -> None:
        """One run cannot support a CI or SD, so both are absent rather than zero."""
        setup = temp_experiment_setup
        for condition, seeds in (("a", range(3)), ("b", range(3)), ("c", range(1))):
            for seed in seeds:
                _add_observation(setup, {"condition_name": condition, "env_name": "e"}, seed, float(seed))

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(missingness="blockwise", n_resamples=50)
        )

        cell = report.cells["c"][""]
        assert (cell.n, cell.ci, cell.sd) == (1, None, None)

    def test_a_cell_below_min_samples_states_why_it_has_no_interval(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Two runs give an estimate and spread, but no CI: a bootstrap of two values is not an interval."""
        setup = temp_experiment_setup
        for condition, seeds in (("a", range(3)), ("b", range(3)), ("c", range(2))):
            for seed in seeds:
                _add_observation(setup, {"condition_name": condition, "env_name": "e"}, seed, float(seed))

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(missingness="blockwise", n_resamples=50)
        )

        cell = report.cells["c"][""]
        assert (cell.n, cell.estimate, cell.ci) == (2, 0.5, None)
        assert cell.sd is not None
        assert cell.ci_skipped_reason is not None and "min_samples=3" in cell.ci_skipped_reason
        assert report.cells["a"][""].ci_skipped_reason is None

    def test_intervals_on_fewer_than_thirty_runs_carry_a_coverage_warning(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """Small-n percentile intervals under-cover, so every cell and pair CI below 30 runs says so."""
        setup = temp_experiment_setup
        for seed in range(30):
            _add_observation(setup, {"condition_name": "a"}, seed, float(seed))
            _add_observation(setup, {"condition_name": "b"}, seed, float(seed % 7))
        for seed in range(29):
            _add_observation(setup, {"condition_name": "c"}, seed, float(seed % 5))

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(missingness="blockwise", n_resamples=50)
        )

        flagged = {w.condition for w in report.warnings if w.code == BakeoffWarningCode.SMALL_SAMPLE_COVERAGE}
        assert flagged == {"c", "a - c", "b - c"}

    def test_cells_report_a_tolerance_interval_only_with_enough_runs(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """With enough runs the interval is the distribution-free one; below that it states the runs needed."""
        setup = temp_experiment_setup
        for seed in range(14):
            _add_observation(setup, {"condition_name": "a"}, seed, float(seed))
            _add_observation(setup, {"condition_name": "b"}, seed, float(seed % 3))
        spec = BakeoffSpec(n_resamples=50, tolerance_coverage=0.7)

        enough = bakeoff_report(_load(setup), "metric", ["a", "b"], spec=spec).cells["a"][""]
        strict = bakeoff_report(
            _load(setup), "metric", ["a", "b"], spec=replace(spec, tolerance_coverage=0.9)
        ).cells["a"][""]

        expected = pointwise_tolerance_interval(np.arange(14.0), confidence=0.95, coverage=0.7)
        assert enough.tolerance == (pytest.approx(expected.ci_low), pytest.approx(expected.ci_high))
        assert enough.tolerance_min_runs == 14
        assert strict.tolerance is None
        assert strict.tolerance_min_runs == 46

    def test_cells_name_the_run_closest_to_the_median(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The representative run is the one whose score sits at the cell median."""
        setup = temp_experiment_setup
        for seed, value in enumerate([5.0, 100.0, 1.0]):
            _add_observation(setup, {"condition_name": "a"}, seed, value)
            _add_observation(setup, {"condition_name": "b"}, seed, 0.0)
        dataset = _load(setup)
        median_run = dataset.runs.filter((pl.col("condition_name") == "a") & (pl.col("seed") == 0))["run_id"].item()

        report = bakeoff_report(dataset, "metric", ["a", "b"], spec=BakeoffSpec(n_resamples=50))

        assert report.cells["a"][""].median_run_id == median_run


    def test_report_lists_every_run_behind_each_cell(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Each cell's scores are recoverable from the report alone, keyed by run and seed."""
        setup = temp_experiment_setup
        for seed in range(3):
            _add_observation(setup, {"algorithm": "ppo", "env_source": "cartpole"}, seed, float(seed))
            _add_observation(setup, {"algorithm": "sac", "env_source": "cartpole"}, seed, 10.0)
        dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

        report = bakeoff_report(
            dataset, "metric", ["ppo", "sac"], block_by=["env_name"], spec=BakeoffSpec(n_resamples=20)
        )

        ppo = sorted((run.seed, run.value) for run in report.runs if run.condition == "ppo")
        assert ppo == [(0, 0.0), (1, 1.0), (2, 2.0)]
        assert {run.block for run in report.runs} == {"cartpole"}
        assert {run.run_id for run in report.runs} == set(dataset.runs["run_id"].to_list())

def test_bakeoff_blocks_by_a_declared_sweep_axis(temp_experiment_setup: ExperimentSetup) -> None:
    """Sweep-axis columns live on runs, not metric rows, so blocking by one must still reach every check."""
    setup = temp_experiment_setup
    for condition, offset in (("a", 1.0), ("b", 0.0)):
        for seed in range(3):
            _add_curve_observation(
                setup, {"condition_name": condition, "learning_rate": "low"}, seed, [0.0, seed + offset]
            )
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    report = bakeoff_report(
        dataset, "metric", ["a", "b"], block_by=["learning_rate"], spec=BakeoffSpec(n_resamples=50)
    )

    assert report.cells["a"]["low"].n == 3


def test_bakeoff_keeps_runs_without_a_blocking_axis_in_their_own_block(temp_experiment_setup: ExperimentSetup) -> None:
    """A run the blocking axis does not apply to forms a null block instead of silently vanishing."""
    setup = temp_experiment_setup
    for seed in range(3):
        _add_observation(setup, {"condition_name": "shared"}, seed, float(seed))
        _add_observation(setup, {"condition_name": "twin"}, seed, float(seed))
        _add_observation(setup, {"condition_name": "adversarial", "eta": 5.0}, seed, float(seed))
    eta = SweepAxis("eta", SweepValueType.FLOAT, when={"condition_name": ("adversarial",)})
    dataset = _load(setup, ExperimentDimensions(sweep_axes=(eta,)))

    report = bakeoff_report(
        dataset,
        "metric",
        ["shared", "twin", "adversarial"],
        block_by=["eta"],
        spec=BakeoffSpec(missingness="blockwise", n_resamples=50),
    )

    assert report.blocks == ["None", "5.0"]
    assert report.cells["shared"]["None"].n == 3
    assert report.cells["adversarial"]["5.0"].n == 3


class TestSharedReferent:
    ETA = SweepAxis("eta", SweepValueType.FLOAT, when={"condition_name": ("adversarial", "ortho")})

    def _per_eta_arms(self, setup: ExperimentSetup, shared_seeds: int = 4) -> ExperimentDataset:
        for seed in range(shared_seeds):
            _add_observation(setup, {"condition_name": "shared"}, seed, float(seed))
        for condition, offset in (("adversarial", 1.0), ("ortho", 3.0)):
            for eta in (2.0, 5.0):
                for seed in range(4):
                    _add_observation(setup, {"condition_name": condition, "eta": eta}, seed, seed + offset * eta)
        return load_experiment_dataset(setup.db_path, "test-exp", dimensions=ExperimentDimensions(sweep_axes=(self.ETA,)), partial=True)

    def _per_eta_report(self, dataset: ExperimentDataset):
        return bakeoff_report(
            dataset,
            "metric",
            ["adversarial", "ortho", "shared"],
            block_by=["eta"],
            shared_across=["eta"],
            spec=BakeoffSpec(n_resamples=50),
            pairs=[("adversarial", "shared"), ("ortho", "shared")],
        )

    def test_an_axis_free_referent_is_compared_in_every_block_of_the_axis(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """The same referent runs are subtracted from each eta block's arms, and nothing forms a null block."""
        report = self._per_eta_report(self._per_eta_arms(temp_experiment_setup))

        assert report.blocks == ["2.0", "5.0"]
        assert report.shared_across == {"eta": ("shared",)}
        assert report.family_size == 4
        assert report.difference("adversarial", "shared", "2.0").estimate == pytest.approx(2.0)
        assert report.difference("ortho", "shared", "5.0").estimate == pytest.approx(15.0)
        assert all(item.p_value is not None for item in report.differences)

    def test_a_reused_run_is_listed_once_per_block_but_counted_once(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Report runs show where each referent run was used; dataset accounting still counts it once."""
        dataset = self._per_eta_arms(temp_experiment_setup)

        report = self._per_eta_report(dataset)

        shared_runs = [run for run in report.runs if run.condition == "shared"]
        assert sorted({run.block for run in shared_runs}) == ["2.0", "5.0"]
        assert len(shared_runs) == 8
        assert len({run.run_id for run in shared_runs}) == 4
        shared_accounting = [cell for cell in dataset.accounting.cells if dict(cell.cell)["condition_name"] == "shared"]
        assert [(dict(cell.cell)["eta"], cell.completed) for cell in shared_accounting] == [(None, 4)]

    def test_reused_runs_skip_only_the_omnibus_test(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Blocks sharing runs are dependent, so the omnibus is skipped with a reason while paired tests remain."""
        report = self._per_eta_report(self._per_eta_arms(temp_experiment_setup))

        assert report.omnibus is None
        assert report.omnibus_skipped_reason is not None and "not independent" in report.omnibus_skipped_reason
        assert report.tests_skipped_reason is None

    def test_a_referent_missing_seed_is_traced_to_its_own_accounting_cell(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """The referent's accounting cell has no eta, so its failed run is still found for every eta block."""
        setup = temp_experiment_setup
        _add_failed_run(setup, {"condition_name": "shared"}, 3)
        dataset = self._per_eta_arms(setup, shared_seeds=3)

        with pytest.raises(IncompleteBlocksError) as raised:
            self._per_eta_report(dataset)

        assert raised.value.cells == (
            IncompleteCell("shared", "2.0", (3,), failed=1, pending=0, excluded=0),
            IncompleteCell("shared", "5.0", (3,), failed=1, pending=0, excluded=0),
        )

    def test_a_tuned_referent_is_selected_separately_in_each_block(self, temp_experiment_setup: ExperimentSetup) -> None:
        """In champion mode the axis-free referent is tuned within each block it joins, against that block's arms."""
        setup = temp_experiment_setup
        noise = np.random.default_rng(3)
        for learning_rate, gain in (("low", 0.0), ("high", 1.0)):
            for seed in range(6):
                _add_observation(setup, {"condition_name": "qrc", "learning_rate": learning_rate}, seed, gain + noise.normal())
                for num_heads in (5, 50):
                    value = 2.0 + gain + num_heads / 50 + noise.normal()
                    metadata: dict[str, ParameterValue] = {
                        "condition_name": "gi_qrc",
                        "learning_rate": learning_rate,
                        "num_heads": num_heads,
                    }
                    _add_observation(setup, metadata, seed, value)
        heads = SweepAxis("num_heads", SweepValueType.INTEGER, when={"condition_name": ("gi_qrc",)})
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING), heads)))

        report = bakeoff_report(
            dataset,
            "metric",
            ["gi_qrc", "qrc"],
            select_champion_over=["learning_rate", "num_heads"],
            block_by=["num_heads"],
            shared_across=["num_heads"],
            spec=BakeoffSpec(n_resamples=100),
        )

        assert report.blocks == ["5", "50"]
        assert report.champions is not None
        assert {block: champions["qrc"].winning_config["num_heads"] for block, champions in report.champions.items()} == {
            "5": None,
            "50": None,
        }
        assert all(item.estimate is not None and item.n_paired == 6 for item in report.differences)

    @pytest.mark.parametrize(
        ("block_by", "shared_across", "message"),
        [
            (["eta"], ["learning_rate"], "block_by axes declared with a `when` rule"),
            (["learning_rate"], ["eta"], "block_by axes declared with a `when` rule"),
            (["learning_rate"], ["learning_rate"], "block_by axes declared with a `when` rule"),
        ],
        ids=["not-blocked", "not-in-block-by", "unconditional-axis"],
    )
    def test_rejects_a_shared_axis_that_is_not_a_conditional_block_axis(
        self, temp_experiment_setup: ExperimentSetup, block_by: list[str], shared_across: list[str], message: str
    ) -> None:
        """Sharing is only meaningful for a blocking axis that some arms lack by declaration."""
        setup = temp_experiment_setup
        for seed in range(3):
            _add_observation(setup, {"condition_name": "shared", "learning_rate": "low"}, seed, 0.0)
            _add_observation(setup, {"condition_name": "adversarial", "learning_rate": "low", "eta": 2.0}, seed, 1.0)
        axes = (SweepAxis("learning_rate", SweepValueType.STRING), self.ETA)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=axes))

        with pytest.raises(ValueError, match=message):
            bakeoff_report(dataset, "metric", ["adversarial", "shared"], block_by=block_by, shared_across=shared_across)

    def test_rejects_a_condition_that_lacks_the_axis_on_only_some_runs(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A referent must lack the axis on every run; otherwise which of its runs to reuse is ambiguous."""
        setup = temp_experiment_setup
        for seed in range(3):
            _add_observation(setup, {"condition_name": "a", "variant": "x", "eta": 2.0}, seed, 0.0)
            _add_observation(setup, {"condition_name": "a", "variant": "y"}, seed + 10, 0.0)
            _add_observation(setup, {"condition_name": "b", "variant": "x", "eta": 2.0}, seed, 1.0)
        eta = SweepAxis("eta", SweepValueType.FLOAT, when={"variant": ("x",)})
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(eta,)))

        with pytest.raises(ValueError, match=r"\['a'\] lack 'eta' on only some runs"):
            bakeoff_report(dataset, "metric", ["a", "b"], block_by=["eta"], shared_across=["eta"])

    def test_a_referent_run_with_no_block_to_join_fails_loudly(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A referent run whose other coordinates match no block would otherwise silently vanish."""
        setup = temp_experiment_setup
        for seed in range(3):
            for task in ("t1", "t2"):
                _add_observation(setup, {"condition_name": "shared", "task": task}, seed, 0.0)
            _add_observation(setup, {"condition_name": "adversarial", "task": "t1", "eta": 2.0}, seed, 1.0)
        axes = (SweepAxis("task", SweepValueType.STRING), self.ETA)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=axes))

        with pytest.raises(InsufficientDataError, match="3 run\\(s\\) match no block") as raised:
            bakeoff_report(dataset, "metric", ["adversarial", "shared"], block_by=["task", "eta"], shared_across=["eta"])

        assert [cell.coordinates for cell in raised.value.cells] == [{"condition": "shared"}]


class TestRunDistributionFigures:
    def test_bakeoff_draws_one_run_distribution_figure_per_block(
        self, temp_experiment_setup: ExperimentSetup, tmp_path: Path
    ) -> None:
        """Each block gets a figure of per-run scores under the given directory, so the distribution is inspectable."""
        setup = temp_experiment_setup
        for environment in ("cartpole", "mountaincar"):
            for seed in range(3):
                _add_observation(setup, {"algorithm": "ppo", "env_source": environment}, seed, float(seed))
                _add_observation(setup, {"algorithm": "sac", "env_source": environment}, seed, 1.0)
        dataset = _load(setup, ExperimentDimensions(condition="algorithm", environment="env_source"))

        report = bakeoff_report(dataset, "metric", ["ppo", "sac"], block_by=["env_name"], spec=BakeoffSpec(n_resamples=20))

        paths = write_bakeoff_plots(report, tmp_path, "headline")

        assert sorted(paths) == ["cartpole", "mountaincar"]
        assert all(path.parent == tmp_path and path.exists() for path in paths.values())


class TestPairedDifferences:
    def test_an_underpowered_pair_is_reported_as_skipped(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A pair with fewer paired runs than min_samples stays in the report with its reason."""
        setup = temp_experiment_setup
        for condition, seeds in (("a", range(4)), ("b", range(4)), ("c", range(2))):
            for seed in seeds:
                _add_observation(setup, {"condition_name": condition}, seed, float(seed) + len(condition))

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(missingness="blockwise", n_resamples=50)
        )

        skipped = report.difference("a", "c")
        assert (skipped.estimate, skipped.ci, skipped.p_value, skipped.n_paired) == (None, None, None, 2)
        assert skipped.skipped_reason is not None and "min_samples=3" in skipped.skipped_reason
        assert [(item.minuend, item.subtrahend) for item in report.differences] == [("a", "b"), ("a", "c"), ("b", "c")]

    def test_difference_intervals_are_adjusted_for_the_whole_family(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """Three pairs share a joint 95% level, so each interval is a Bonferroni 1 - 0.05/3 interval."""
        setup = temp_experiment_setup
        for condition, offset in (("a", 0.0), ("b", 1.0), ("c", 2.0)):
            for seed in range(5):
                _add_observation(setup, {"condition_name": condition}, seed, offset + seed * 0.1 + (seed % 2))

        report = bakeoff_report(_load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(n_resamples=200))

        assert report.family_size == 3
        assert report.comparison_confidence == pytest.approx(1 - 0.05 / 3)
        assert [item.confidence for item in report.differences] == [pytest.approx(1 - 0.05 / 3)] * 3
        assert report.cells["a"][""].confidence == pytest.approx(0.95)

    def test_skipped_pairs_still_count_in_the_holm_family(self, temp_experiment_setup: ExperimentSetup) -> None:
        """One tested pair among three planned is adjusted as one of three, not as the only hypothesis."""
        setup = temp_experiment_setup
        for condition, seeds in (("a", range(4)), ("b", range(4)), ("c", range(2))):
            for seed in seeds:
                value = float(seed) * (2.0 if condition == "a" else 1.0) + (1.0 if condition == "a" else 0.0)
                _add_observation(setup, {"condition_name": condition}, seed, value)

        report = bakeoff_report(
            _load(setup), "metric", ["a", "b", "c"], spec=BakeoffSpec(missingness="blockwise", n_resamples=100)
        )

        # Four all-positive paired differences give an exact two-sided sign-flip p of 2/16.
        assert report.difference("a", "b").p_value == pytest.approx(3 * 2 / 16)


    def test_planned_pairs_alone_form_the_comparison_family(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Comparing two arms against a baseline plans two differences and adjusts for two, not three."""
        setup = temp_experiment_setup
        for condition, offset in (("base", 0.0), ("a", 1.0), ("b", 2.0)):
            for seed in range(5):
                _add_observation(setup, {"condition_name": condition}, seed, offset + seed * 0.1 + (seed % 2))

        report = bakeoff_report(
            _load(setup),
            "metric",
            ["base", "a", "b"],
            spec=BakeoffSpec(n_resamples=200),
            pairs=[("a", "base"), ("b", "base")],
        )

        assert [(item.minuend, item.subtrahend) for item in report.differences] == [("a", "base"), ("b", "base")]
        assert report.family_size == 2
        assert report.comparison_confidence == pytest.approx(1 - 0.05 / 2)

    @pytest.mark.parametrize(
        "pairs",
        [[("a", "missing")], [("a", "a")], [("a", "b"), ("b", "a")], []],
        ids=["unknown-condition", "self-comparison", "repeated-pair", "empty"],
    )
    def test_rejects_malformed_planned_pairs(
        self, temp_experiment_setup: ExperimentSetup, pairs: list[tuple[str, str]]
    ) -> None:
        """A planned pair must compare two distinct declared conditions, and each pair only once."""
        setup = temp_experiment_setup
        for condition in ("a", "b"):
            for seed in range(3):
                _add_observation(setup, {"condition_name": condition}, seed, float(seed))

        with pytest.raises(ValueError, match="pairs"):
            bakeoff_report(_load(setup), "metric", ["a", "b"], pairs=pairs)

class TestChampionComparisons:
    @staticmethod
    def _tuned_arms(setup: ExperimentSetup, configs_for_b: tuple[str, ...] = ("low", "high")) -> ExperimentDataset:
        noise = np.random.default_rng(1)
        for condition, configs in (("a", ("low", "high")), ("b", configs_for_b)):
            for learning_rate in configs:
                for seed in range(6):
                    value = {"a": 5.0, "b": 3.0}[condition] + (1.0 if learning_rate == "high" else 0.0) + noise.normal()
                    _add_observation(setup, {"condition_name": condition, "learning_rate": learning_rate}, seed, value)
        return _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    def test_champion_difference_carries_selection_uncertainty(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The headline is the hierarchical per-sample difference over both grids, not raw champions."""
        dataset = self._tuned_arms(temp_experiment_setup)
        spec = BakeoffSpec(n_resamples=300)

        report = bakeoff_report(dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=spec)
        expected = best_hypers(
            dataset,
            "metric",
            group_by=[dataset.dimensions.condition],
            difference_between=("a", "b"),
            n_resamples=300,
            random_seed=0,
        )

        difference = report.difference("a", "b")
        assert difference.method == "hierarchical per-sample bootstrap, selection included"
        assert difference.estimate == pytest.approx(expected.mean_diff)
        assert difference.ci == pytest.approx(expected.estimate_ci)
        assert difference.n_paired == 6

    def test_champion_mode_runs_no_tests_on_the_selecting_seeds(self, temp_experiment_setup: ExperimentSetup) -> None:
        """No p-value or omnibus test is computed on champions picked from the same seeds; the report says why."""
        dataset = self._tuned_arms(temp_experiment_setup)

        report = bakeoff_report(
            dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=BakeoffSpec(n_resamples=50)
        )

        assert report.omnibus is None
        assert report.difference("a", "b").p_value is None
        assert report.tests_skipped_reason is not None and "selected" in report.tests_skipped_reason

    def test_an_uncompared_condition_takes_no_part_in_selection(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A condition outside ``conditions`` is neither tuned nor scored, however many configurations it has."""
        setup = temp_experiment_setup
        dataset = self._tuned_arms(setup)
        for seed in range(6):
            _add_observation(setup, {"condition_name": "c", "learning_rate": "low"}, seed, 0.0)
        with_bystander = _load(setup, dataset.dimensions)

        report = bakeoff_report(
            with_bystander, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=BakeoffSpec(n_resamples=50)
        )
        alone = bakeoff_report(
            dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=BakeoffSpec(n_resamples=50)
        )

        assert report.champions is not None and set(report.champions[""]) == {"a", "b"}
        assert report.difference("a", "b") == alone.difference("a", "b")

    def test_an_arm_with_nothing_to_tune_fails_loudly(self, temp_experiment_setup: ExperimentSetup) -> None:
        """A single configuration cannot be a selected champion, so the comparison refuses rather than falls back."""
        dataset = self._tuned_arms(temp_experiment_setup, configs_for_b=("low",))

        with pytest.raises(ValueError, match="condition 'b' .* 1 configuration"):
            bakeoff_report(
                dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=BakeoffSpec(n_resamples=50)
            )

    def test_champion_mode_rejects_a_median_estimand(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The hierarchical bootstrap estimates a mean; a median spec would be silently ignored."""
        dataset = self._tuned_arms(temp_experiment_setup)

        with pytest.raises(ValueError, match="estimand must be 'mean'"):
            bakeoff_report(
                dataset, "metric", ["a", "b"], select_champion_over=["learning_rate"], spec=BakeoffSpec(estimand="median")
            )

    def test_champion_mode_rejects_an_expanded_interval(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The hierarchical bootstrap reads percentile bounds; an expanded-interval spec would be silently ignored."""
        dataset = self._tuned_arms(temp_experiment_setup)

        with pytest.raises(ValueError, match="interval must be 'percentile'"):
            bakeoff_report(
                dataset,
                "metric",
                ["a", "b"],
                select_champion_over=["learning_rate"],
                spec=BakeoffSpec(interval="expanded_percentile"),
            )


class TestUntunedReferent:
    @staticmethod
    def _tuned_against_fixed(setup: ExperimentSetup, referent_configs: tuple[str, ...] = ("low",)) -> ExperimentDataset:
        noise = np.random.default_rng(5)
        for seed in range(8):
            for learning_rate, value in (("low", 4.0), ("high", 6.0)):
                _add_observation(setup, {"condition_name": "tuned", "learning_rate": learning_rate}, seed, value + noise.normal(0, 0.1))
            for learning_rate in referent_configs:
                _add_observation(setup, {"condition_name": "fixed", "learning_rate": learning_rate}, seed, 1.0 + noise.normal(0, 0.1))
        return _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

    @pytest.mark.parametrize(("higher_is_better", "expected"), [(True, 5.0), (False, 3.0)])
    def test_a_tuned_champion_is_compared_with_a_declared_fixed_referent(
        self, temp_experiment_setup: ExperimentSetup, higher_is_better: bool, expected: float
    ) -> None:
        """The tuned arm's champion is selected; the referent's single configuration is used as it is."""
        dataset = self._tuned_against_fixed(temp_experiment_setup)

        report = bakeoff_report(
            dataset,
            "metric",
            ["tuned", "fixed"],
            select_champion_over=["learning_rate"],
            untuned=["fixed"],
            higher_is_better=higher_is_better,
            spec=BakeoffSpec(n_resamples=200),
        )

        difference = report.difference("tuned", "fixed")
        assert difference.estimate is not None and difference.ci is not None
        assert difference.estimate == pytest.approx(expected, abs=0.1)
        assert difference.ci[0] < difference.estimate < difference.ci[1]
        assert difference.n_paired == 8

    def test_the_referent_is_recorded_as_untuned_with_no_selection_stage(self, temp_experiment_setup: ExperimentSetup) -> None:
        """The report states which arm was fixed, and its difference names the plain bootstrap it received."""
        dataset = self._tuned_against_fixed(temp_experiment_setup)

        report = bakeoff_report(
            dataset, "metric", ["tuned", "fixed"], select_champion_over=["learning_rate"], untuned=["fixed"], spec=BakeoffSpec(n_resamples=50)
        )

        assert report.untuned == ("fixed",)
        assert report.champions is not None and set(report.champions[""]) == {"tuned"}
        assert report.cells["fixed"][""].n == 8
        method = report.difference("tuned", "fixed").method
        assert "selection included for tuned" in method
        assert "untuned referent fixed, no selection" in method

    def test_a_declared_referent_with_several_configurations_is_refused(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Declaring a tuned grid untuned would silently pick one configuration, so it fails instead."""
        dataset = self._tuned_against_fixed(temp_experiment_setup, referent_configs=("low", "high"))

        with pytest.raises(ValueError, match="'fixed' is declared untuned but has 2 configurations"):
            bakeoff_report(dataset, "metric", ["tuned", "fixed"], select_champion_over=["learning_rate"], untuned=["fixed"])

    @pytest.mark.parametrize(
        ("select_champion_over", "untuned", "message"),
        [
            (None, ["fixed"], "give select_champion_over"),
            (["learning_rate"], ["other"], "untuned names conditions outside"),
            (["learning_rate"], ["tuned", "fixed"], "needs at least one tuned condition"),
        ],
        ids=["without-champions", "unknown-condition", "nothing-tuned"],
    )
    def test_rejects_an_untuned_declaration_that_cannot_apply(
        self,
        temp_experiment_setup: ExperimentSetup,
        select_champion_over: list[str] | None,
        untuned: list[str],
        message: str,
    ) -> None:
        """An untuned referent only has meaning beside at least one tuned arm in a champion comparison."""
        dataset = self._tuned_against_fixed(temp_experiment_setup)

        with pytest.raises(ValueError, match=message):
            bakeoff_report(dataset, "metric", ["tuned", "fixed"], select_champion_over=select_champion_over, untuned=untuned)


class TestSmallSampleCoverageOnChampions:
    @pytest.mark.parametrize(("n_seeds", "warned"), [(29, True), (30, False)])
    def test_a_champion_interval_on_fewer_than_thirty_runs_carries_a_coverage_warning(
        self, temp_experiment_setup: ExperimentSetup, n_seeds: int, warned: bool
    ) -> None:
        """The tuned-champion CI under-covers at small n exactly like a cell CI, so it says so below 30 runs."""
        setup = temp_experiment_setup
        for learning_rate, offset in (("low", 0.0), ("high", 1.0)):
            for seed in range(n_seeds):
                _add_observation(setup, {"condition_name": "a", "learning_rate": learning_rate}, seed, offset + seed % 4)
        dataset = _load(setup, ExperimentDimensions(sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)))

        report = best_hypers(dataset, "metric", n_resamples=32)

        codes = [w.code for w in report.warnings]
        assert codes == ([BakeoffWarningCode.SMALL_SAMPLE_COVERAGE] if warned else [])

    @pytest.mark.parametrize(("n_seeds", "warned"), [(29, True), (30, False)])
    def test_a_champion_difference_interval_on_fewer_than_thirty_shared_runs_carries_a_coverage_warning(
        self, temp_experiment_setup: ExperimentSetup, n_seeds: int, warned: bool
    ) -> None:
        """The paired champion difference rests on the shared seeds, so their count decides the caveat."""
        setup = temp_experiment_setup
        for algorithm, base in (("a", 1.0), ("b", 0.0)):
            for learning_rate, offset in (("low", 0.0), ("high", 1.0)):
                for seed in range(n_seeds):
                    _add_arm_observation(setup, algorithm, learning_rate, seed, base + offset + seed % 4)
        dataset = _load(
            setup,
            ExperimentDimensions(condition="algorithm", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)),
        )

        report = best_hypers(dataset, "metric", group_by=["algorithm"], difference_between=("a", "b"), n_resamples=32)

        codes = [w.code for w in report.warnings]
        assert codes == ([BakeoffWarningCode.SMALL_SAMPLE_COVERAGE] if warned else [])


_ACROSS = ExperimentDimensions(
    condition="algorithm", environment="env_source", sweep_axes=(SweepAxis("learning_rate", SweepValueType.STRING),)
)
# Each environment orders the rates differently, on returns a thousand times apart in scale.
_ENVIRONMENT_RETURNS = {"big": {"a": 2000.0, "b": 1000.0, "c": 0.0}, "small": {"a": 0.0, "b": 2.0, "c": 1.0}}


def _add_across(setup: ExperimentSetup, sign: float = 1.0, seeds: range = range(3)) -> None:
    for environment, returns in _ENVIRONMENT_RETURNS.items():
        for learning_rate, value in returns.items():
            for seed in seeds:
                metadata: dict[str, ParameterValue] = {
                    "algorithm": "dqn", "env_source": environment, "learning_rate": learning_rate
                }
                _add_observation(setup, metadata, seed, sign * (value + 0.01 * seed))


class TestCrossEnvironmentHypers:
    @pytest.mark.parametrize("higher_is_better", [True, False])
    def test_picks_the_best_rate_by_percentile_not_by_raw_return(
        self, temp_experiment_setup: ExperimentSetup, higher_is_better: bool
    ) -> None:
        """Rate b, second in the large-scale environment and first in the small one, wins.

        Pooled raw returns would pick a, which only the large-scale environment favours. b's seeds sit at
        ranks 4-6 and 7-9 of nine runs, so its mean mid-CDF percentile is 2/3, whatever the metric's direction.
        """
        _add_across(temp_experiment_setup, 1.0 if higher_is_better else -1.0)

        reports = cross_environment_hypers(
            _load(temp_experiment_setup, _ACROSS), "metric", ["algorithm"], higher_is_better=higher_is_better
        )

        assert reports[("dqn",)].winning_config == {"learning_rate": "b"}
        assert reports[("dqn",)].raw_mean == pytest.approx(2 / 3)

    def test_every_arm_weighs_equally_in_each_environment_s_reference(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """An arm with twice the runs does not dominate the reference.

        Strong (four rates) beats every run of weak (two rates). Strong's champion d sits at mean mid-CDF 10.5/12
        in its own runs and 1 in weak's, so 0.9375; weak's champion b sits at 4.5/6 in its own and 0 in strong's,
        so 0.375. Pooling all eighteen runs would give 16.5/18 and 4.5/18 instead.
        """
        for algorithm, offset, rates in (("strong", 100.0, "abcd"), ("weak", 0.0, "ab")):
            for environment in ("big", "small"):
                for index, learning_rate in enumerate(rates):
                    for seed in range(3):
                        metadata: dict[str, ParameterValue] = {
                            "algorithm": algorithm, "env_source": environment, "learning_rate": learning_rate
                        }
                        _add_observation(temp_experiment_setup, metadata, seed, offset + 10.0 * index + seed)

        reports = cross_environment_hypers(_load(temp_experiment_setup, _ACROSS), "metric", ["algorithm"])

        assert reports[("strong",)].raw_mean == pytest.approx(0.9375)
        assert reports[("weak",)].raw_mean == pytest.approx(0.375)

    def test_a_seed_missing_an_environment_is_left_out_with_all_its_runs(
        self, temp_experiment_setup: ExperimentSetup
    ) -> None:
        """Seed 3 ran only in the large-scale environment, so its runs are reported as left out."""
        _add_across(temp_experiment_setup)
        for learning_rate, value in _ENVIRONMENT_RETURNS["big"].items():
            metadata: dict[str, ParameterValue] = {"algorithm": "dqn", "env_source": "big", "learning_rate": learning_rate}
            _add_observation(temp_experiment_setup, metadata, 3, value)
        dataset = _load(temp_experiment_setup, _ACROSS)

        report = cross_environment_hypers(dataset, "metric", ["algorithm"])[("dqn",)]

        assert set(report.unpaired_run_ids) == set(dataset.runs.filter(pl.col("seed") == 3)["run_id"].to_list())
        assert report.winning_config == {"learning_rate": "b"}

    def test_needs_an_environment_dimension_it_does_not_group_by(self, temp_experiment_setup: ExperimentSetup) -> None:
        """Without an environment dimension, or grouping by it, there is nothing to select across."""
        _add_across(temp_experiment_setup)
        no_environment = replace(_ACROSS, environment=None)

        with pytest.raises(ValueError, match="environment"):
            cross_environment_hypers(_load(temp_experiment_setup, no_environment), "metric", ["algorithm"])
        with pytest.raises(ValueError, match="environment"):
            cross_environment_hypers(_load(temp_experiment_setup, _ACROSS), "metric", ["env_source"])

