"""Behavior tests for counting runs past a declared divergence bound."""

from __future__ import annotations

from pathlib import Path

import pytest
from research_analysis.dataset.loading import load_experiment_dataset
from research_analysis.dataset.types import ExperimentDataset
from research_analysis.divergence import DivergenceBound, diverged_runs
from research_analysis.testing import SyntheticExperiment, SyntheticRunSpec

_CURVES = {
    "calm": (1.0, -5.0, 9.0),
    "at the limit": (10.0, -10.0, 3.0),
    "blew up then recovered": (1.0, -50.0, 2.0),
    "went nan": (1.0, float("nan"), 2.0),
}


def _dataset(tmp_path: Path, metrics: tuple[str, ...] | None = None) -> tuple[ExperimentDataset, dict[str, int]]:
    setup = SyntheticExperiment(tmp_path, "divergence")
    specs = [
        SyntheticRunSpec(seed, {"condition_name": name}, curve_metrics={"q_max": curve, "return": (0.0, 0.0, 0.0)})
        for seed, (name, curve) in enumerate(_CURVES.items())
    ]
    setup.add_execution(specs)
    dataset = load_experiment_dataset(setup.db_path, "divergence", metrics=metrics, partial=True)
    run_ids = {row["condition_name"]: row["run_id"] for row in dataset.runs.iter_rows(named=True)}
    return dataset, run_ids


class TestDivergedRuns:
    def test_any_step_past_the_limit_or_non_finite_diverges_the_run(self, tmp_path: Path) -> None:
        """A run counts once it leaves the bound at any step, even if it later recovers; reaching the limit is inside."""
        dataset, run_ids = _dataset(tmp_path)

        diverged = diverged_runs(dataset, DivergenceBound("q_max", 10.0))

        assert diverged == {run_ids["blew up then recovered"], run_ids["went nan"]}

    def test_an_unloaded_metric_fails_instead_of_counting_nothing(self, tmp_path: Path) -> None:
        """A bound on a metric the dataset never loaded must not read as zero diverged runs."""
        dataset, _ = _dataset(tmp_path, metrics=("return",))

        with pytest.raises(ValueError, match="q_max"):
            diverged_runs(dataset, DivergenceBound("q_max", 10.0))

    @pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_limit_must_be_finite_and_positive(self, limit: float) -> None:
        """A bound that every run or no run trivially leaves is rejected when declared."""
        with pytest.raises(ValueError, match="limit"):
            DivergenceBound("q_max", limit)
