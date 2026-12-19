"""Private two-axis surface implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from research_analysis._reporting_hypers import _load_dataset_hyperparameter_records
from research_analysis._reporting_models import SurfaceCell, SurfaceReport
from research_analysis.dataset.types import ExperimentDataset
from research_analysis.divergence import DivergenceBound, diverged_runs
from research_analysis.intervals import student_t_ci
from research_analysis.performance import FINAL_VALUE, PerformanceMeasure


def _cell(row: Any, column: Any, records: list[dict[str, Any]], diverged: frozenset[int] | None, confidence: float) -> SurfaceCell:
    values = np.array([record["value"] for record in records], dtype=np.float64)
    ci = None
    if len(values) >= 2:
        interval = student_t_ci(values, confidence=confidence)
        ci = (float(interval.ci_low), float(interval.ci_high))
    count = None if diverged is None else sum(record["run_id"] in diverged for record in records)
    return SurfaceCell(row, column, len(values), float(values.mean()), ci, count)


def surface(
    dataset: ExperimentDataset,
    metric_name: str,
    rows: str,
    columns: str,
    group_by: Sequence[str] = (),
    *,
    confidence_level: float = 0.95,
    measure: PerformanceMeasure = FINAL_VALUE,
    divergence: DivergenceBound | None = None,
    where: Mapping[str, Any] | None = None,
) -> dict[tuple[Any, ...], SurfaceReport]:
    """Each (rows, columns) cell's mean over all its runs with a Student-t interval, per ``group_by`` combination.

    Nothing is selected, so no estimate needs correcting for selection. With ``divergence``, each cell also counts
    its runs that left the bound; those runs stay in the mean. ``where`` keeps only runs with those axis values.
    """
    if len({rows, columns, *group_by}) != 2 + len(group_by):
        raise ValueError(f"rows {rows!r}, columns {columns!r} and group_by {list(group_by)!r} must name distinct axes")
    where = where or {}
    keys = sorted({rows, columns, *group_by, *where})
    records = _load_dataset_hyperparameter_records(dataset, keys, metric_name, measure)
    records = [record for record in records if all(record["hypers"][key] == value for key, value in where.items())]
    diverged = None if divergence is None else diverged_runs(dataset, divergence)

    grids: dict[tuple[Any, ...], dict[tuple[Any, Any], list[dict[str, Any]]]] = {}
    for record in records:
        hypers = record["hypers"]
        grid = grids.setdefault(tuple(hypers[axis] for axis in group_by), {})
        grid.setdefault((hypers[rows], hypers[columns]), []).append(record)
    return {
        group: SurfaceReport(
            rows,
            columns,
            tuple(_cell(row, column, grid[(row, column)], diverged, confidence_level) for row, column in sorted(grid)),
            confidence_level,
            measure,
        )
        for group, grid in grids.items()
    }
