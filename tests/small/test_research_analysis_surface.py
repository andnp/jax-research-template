"""Behavior tests for two-axis surfaces of every configuration's mean."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from experiment_definition.parameter import ParameterValue
from research_analysis.dataset.loading import load_experiment_dataset
from research_analysis.dataset.types import ExperimentDataset, ExperimentDimensions, SweepAxis, SweepValueType
from research_analysis.divergence import DivergenceBound
from research_analysis.reporting import SurfaceCell, surface
from research_analysis.testing import SyntheticExperiment, SyntheticRunSpec
from scipy import stats

_DIMENSIONS = ExperimentDimensions(
    condition="algorithm",
    sweep_axes=(SweepAxis("rate", SweepValueType.STRING), SweepAxis("width", SweepValueType.STRING)),
)


def _dataset(tmp_path: Path, runs: list[tuple[str, str, str, float, float]]) -> ExperimentDataset:
    setup = SyntheticExperiment(tmp_path, "surface")
    for seed, (algorithm, rate, width, value, q_max) in enumerate(runs):
        metadata: dict[str, ParameterValue] = {"algorithm": algorithm, "rate": rate, "width": width}
        setup.add_execution([SyntheticRunSpec(seed, metadata, curve_metrics={"return": (value,), "q_max": (q_max,)})])
    return load_experiment_dataset(setup.db_path, "surface", dimensions=_DIMENSIONS, partial=True)


def _cells(
    tmp_path: Path, runs: list[tuple[str, str, str, float, float]], divergence: DivergenceBound | None = None
) -> dict[tuple[object, object], SurfaceCell]:
    report = surface(_dataset(tmp_path, runs), "return", "rate", "width", ["algorithm"], divergence=divergence)[("dqn",)]
    return {(cell.row, cell.column): cell for cell in report.cells}


class TestSurface:
    def test_each_cell_is_the_mean_of_every_run_with_a_student_t_interval(self, tmp_path: Path) -> None:
        """A cell averages all its runs, the diverged one included, with the textbook t interval."""
        values = [1.0, 2.0, 6.0]
        runs = [("dqn", "low", "small", value, 0.0) for value in values] + [("dqn", "high", "small", 9.0, 0.0)] * 2

        cell = _cells(tmp_path, runs)[("low", "small")]

        half = stats.t.ppf(0.975, 2) * np.std(values, ddof=1) / np.sqrt(3)
        assert (cell.n, cell.mean) == (3, pytest.approx(3.0))
        assert cell.ci is not None and np.allclose(cell.ci, (3.0 - half, 3.0 + half))

    def test_a_cell_with_one_run_has_no_interval(self, tmp_path: Path) -> None:
        """One run has a mean but no spread to put an interval on."""
        cell = _cells(tmp_path, [("dqn", "low", "small", 4.0, 0.0)])[("low", "small")]

        assert (cell.n, cell.mean, cell.ci) == (1, 4.0, None)

    def test_diverged_runs_are_counted_per_cell_only_under_a_declared_bound(self, tmp_path: Path) -> None:
        """With a bound each cell counts its runs past it; without one the count is unknown, not zero."""
        runs = [("dqn", "low", "small", 1.0, 5.0), ("dqn", "low", "small", 1.0, 5000.0), ("dqn", "high", "small", 1.0, 5.0)]

        bounded = _cells(tmp_path / "bounded", runs, DivergenceBound("q_max", 1000.0))
        unbounded = _cells(tmp_path / "unbounded", runs)

        assert (bounded[("low", "small")].diverged, bounded[("high", "small")].diverged) == (1, 0)
        assert {cell.diverged for cell in unbounded.values()} == {None}

    def test_each_group_gets_its_own_grid(self, tmp_path: Path) -> None:
        """Grouping by the condition keeps each arm's cells apart."""
        runs = [("dqn", "low", "small", 1.0, 0.0), ("qrc", "low", "small", 7.0, 0.0)]

        reports = surface(_dataset(tmp_path, runs), "return", "rate", "width", ["algorithm"])

        assert {group: report.cells[0].mean for group, report in reports.items()} == {("dqn",): 1.0, ("qrc",): 7.0}

    def test_where_keeps_only_runs_with_those_axis_values(self, tmp_path: Path) -> None:
        """Pinning an axis leaves one slice of the grid, such as a chosen setting across the other axes."""
        runs = [("dqn", "low", "small", 1.0, 0.0), ("dqn", "high", "small", 5.0, 0.0), ("dqn", "high", "wide", 9.0, 0.0)]

        report = surface(_dataset(tmp_path, runs), "return", "width", "algorithm", where={"rate": "high"})[()]

        assert [(cell.row, cell.column, cell.mean) for cell in report.cells] == [("small", "dqn", 5.0), ("wide", "dqn", 9.0)]

    def test_rows_columns_and_groups_must_be_distinct_axes(self, tmp_path: Path) -> None:
        """Tabulating an axis against itself is a declaration error, not an empty grid."""
        dataset = _dataset(tmp_path, [("dqn", "low", "small", 1.0, 0.0)])

        with pytest.raises(ValueError, match="distinct"):
            surface(dataset, "return", "rate", "rate")
        with pytest.raises(ValueError, match="distinct"):
            surface(dataset, "return", "rate", "width", ["rate"])
