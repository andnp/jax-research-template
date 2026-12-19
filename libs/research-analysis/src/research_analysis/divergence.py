"""Count runs whose monitored metric left a declared bound, beyond the non-finite values every report flags."""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl

from research_analysis.dataset.types import ExperimentDataset


@dataclass(frozen=True)
class DivergenceBound:
    """A run diverged once any logged value of ``metric`` is non-finite or larger than ``limit`` in magnitude."""

    metric: str
    limit: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.limit) or self.limit <= 0:
            raise ValueError(f"a divergence limit must be finite and positive, got {self.limit!r}")


def diverged_runs(dataset: ExperimentDataset, bound: DivergenceBound) -> frozenset[int]:
    """The ids of runs that left ``bound`` at any logged step; the dataset must have loaded its metric."""
    values = dataset.metrics.filter(pl.col("metric") == bound.metric)
    if values.is_empty():
        raise ValueError(f"the dataset holds no logged values of {bound.metric!r}")
    outside = values.filter(~pl.col("value").is_finite() | (pl.col("value").abs() > bound.limit))
    return frozenset(outside["run_id"].to_list())
