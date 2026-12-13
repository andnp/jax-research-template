"""Confidence intervals for the mean that are not bootstrap-based."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from research_analysis.non_finite import require_finite_array

type IntervalStatistic = NDArray[np.float64] | np.float64


@dataclass(frozen=True)
class MeanCI:
    """Confidence interval for the mean, pointwise over columns."""

    mean: IntervalStatistic
    ci_low: IntervalStatistic
    ci_high: IntervalStatistic
    confidence: float


def student_t_ci(data: NDArray[np.floating], *, confidence: float = 0.95) -> MeanCI:
    """Student t confidence interval for the mean over seeds (axis 0), independently per column."""
    array = np.asarray(data, dtype=np.float64)
    n_seeds = array.shape[0]
    if n_seeds < 2:
        raise ValueError(f"Need at least 2 samples for a t interval, got {n_seeds}")
    if not 0 < confidence < 1:
        raise ValueError(f"Confidence must be in (0, 1), got {confidence}")
    require_finite_array(array, "student_t_ci data")

    mean = array.mean(axis=0)
    sem = array.std(axis=0, ddof=1) / np.sqrt(n_seeds)
    half_width = stats.t.ppf((1 + confidence) / 2, n_seeds - 1) * sem
    return MeanCI(mean=mean, ci_low=mean - half_width, ci_high=mean + half_width, confidence=confidence)
