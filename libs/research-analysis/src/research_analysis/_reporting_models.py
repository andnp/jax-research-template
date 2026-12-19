"""Private data models shared by the reporting implementation modules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from research_analysis.comparison import BakeoffSpec
from research_analysis.diagnostics.bakeoff import BakeoffWarning
from research_analysis.performance import FinalValue, PerformanceMeasure


@dataclass(frozen=True)
class HyperparameterConfigReport:
    """Bias-corrected estimate of the best hyperparameter configuration's true performance."""

    winning_config: dict[str, Any]
    raw_mean: float
    corrected_mean: float
    maximization_bias: float
    estimate_ci: tuple[float, float]
    confidence_level: float = 0.95
    # 0 when the same config wins under every resample; approaches 1 as the winner
    # becomes as unpredictable as a uniform draw over every candidate config.
    normalized_selection_entropy: float = 0.0
    # Runs left out because their seed was not observed under every configuration.
    unpaired_run_ids: tuple[int, ...] = ()
    measure: PerformanceMeasure = FinalValue()
    warnings: tuple[BakeoffWarning, ...] = ()


@dataclass(frozen=True)
class HyperparameterDifferenceReport:
    """Bias-corrected paired difference between two groups' best hyperparameter configurations."""

    minuend_config: dict[str, Any]
    subtrahend_config: dict[str, Any]
    mean_diff: float
    estimate_ci: tuple[float, float]
    confidence_level: float = 0.95
    # Runs left out because their seed was not observed under every configuration of both groups.
    unpaired_run_ids: tuple[int, ...] = ()
    measure: PerformanceMeasure = FinalValue()
    warnings: tuple[BakeoffWarning, ...] = ()


@dataclass(frozen=True)
class HyperparameterSliceReport:
    """Sensitivity curve for one hyperparameter: selection-corrected best performance vs. a champion-pinned slice."""

    vary: str
    values: list[Any]
    best_performance: list[float]
    # None where the champion-pinned configuration was never run at that value.
    slice_performance: Sequence[float | None]


@dataclass(frozen=True)
class CellSummary:
    """Distribution of one condition's per-run scores within one block; None where too few runs."""

    n: int
    estimate: float | None
    ci: tuple[float, float] | None
    confidence: float
    # Why ``ci`` is None: too few runs for spec.min_samples.
    ci_skipped_reason: str | None
    sd: float | None
    # Distribution-free (spec.tolerance_confidence, spec.tolerance_coverage) interval over runs;
    # None below tolerance_min_runs.
    tolerance: tuple[float, float] | None
    tolerance_min_runs: int
    # The run whose score is closest to the cell median, as a representative curve to inspect.
    median_run_id: int | None


@dataclass(frozen=True)
class RunScore:
    """One run's score under the report's declared measure, in the cell it was summarized in."""

    condition: str
    block: str
    seed: int
    run_id: int
    value: float


@dataclass(frozen=True)
class PairedDifference:
    """``minuend`` minus ``subtrahend`` in one block, paired by seed; estimate None when the pair was skipped."""

    minuend: str
    subtrahend: str
    block: str
    estimate: float | None
    ci: tuple[float, float] | None
    confidence: float
    n_paired: int
    method: str
    # Holm-adjusted across the report's comparison family.
    p_value: float | None
    skipped_reason: str | None

    def reversed(self) -> PairedDifference:
        """The same comparison read as ``subtrahend`` minus ``minuend``."""
        return replace(
            self,
            minuend=self.subtrahend,
            subtrahend=self.minuend,
            estimate=None if self.estimate is None else -self.estimate,
            ci=None if self.ci is None else (-self.ci[1], -self.ci[0]),
        )


@dataclass(frozen=True)
class StatisticalTestDetails:
    test_name: str
    statistic: float
    p_value: float
    effect_size: float | None
    is_significant: bool
    assumptions: dict[str, Any]
    justification: str
    intermediate_tests: dict[str, StatisticalTestDetails]


@dataclass(frozen=True)
class BakeoffReport:
    """A repeatable bakeoff analysis: champion selection, comparison, and caveats in one call.

    ``champions`` is ``None`` when ``select_champion_over`` was not given (the metric is
    already one value per condition per seed per block, nothing to select over). With champions,
    ``cells`` describe each selected configuration's own runs, which carry selection bias; the
    ``differences`` come from the hierarchical bootstrap over each arm's whole grid instead.
    """

    conditions: list[str]
    metric_name: str
    measure: PerformanceMeasure
    spec: BakeoffSpec
    cells: dict[str, dict[str, CellSummary]]
    """[condition][block label] -> that cell's per-run score summary, under ``spec.estimand``."""
    runs: tuple[RunScore, ...]
    """Every run behind ``cells``, so the summaries can be audited and re-plotted."""
    champions: dict[str, dict[str, HyperparameterConfigReport]] | None
    blocks: list[str]
    """Block labels in report order; "" when the report has no blocking axes."""
    omnibus: StatisticalTestDetails | None
    tests_skipped_reason: str | None
    """Why the omnibus test and p-values are absent, e.g. for tuned-champion comparisons."""
    omnibus_skipped_reason: str | None
    """Why only the omnibus test is absent, e.g. when shared referent runs make blocks dependent."""
    shared_across: dict[str, tuple[str, ...]]
    """Shared block axis -> the conditions it does not apply to, whose runs join every block of that axis."""
    untuned: tuple[str, ...]
    """Single-configuration referents in a tuned-champion comparison: no selection stage, and no champion entry."""
    differences: tuple[PairedDifference, ...]
    """Every planned (block, pair) comparison, including pairs skipped for too few paired runs."""
    family_size: int
    # Bonferroni per-comparison confidence keeping every difference CI jointly at spec.confidence_level.
    comparison_confidence: float
    warnings: tuple[BakeoffWarning, ...]

    def difference(self, minuend: str, subtrahend: str, block: str = "") -> PairedDifference:
        """Return the ``minuend - subtrahend`` comparison in ``block`` (a block label; "" when unblocked)."""
        for item in self.differences:
            if item.block != block:
                continue
            if (item.minuend, item.subtrahend) == (minuend, subtrahend):
                return item
            if (item.minuend, item.subtrahend) == (subtrahend, minuend):
                return item.reversed()
        raise KeyError(f"no comparison of {minuend!r} and {subtrahend!r} in block {block!r}")


BlockKey = tuple[tuple[str, object], ...]
"""A block's coordinates as (column, value) pairs; empty when a report has no blocking axes."""


@dataclass(frozen=True)
class SurfaceCell:
    """One grid point's mean over every one of its runs, diverged runs included; ``ci`` is None below two runs."""

    row: Any
    column: Any
    n: int
    mean: float
    ci: tuple[float, float] | None
    # None when no divergence bound was declared, so zero always means none of the runs left it.
    diverged: int | None


@dataclass(frozen=True)
class SurfaceReport:
    """Every observed (row, column) combination of two axes, with no configuration selected."""

    rows: str
    columns: str
    cells: tuple[SurfaceCell, ...]
    confidence_level: float
    measure: PerformanceMeasure = FinalValue()
