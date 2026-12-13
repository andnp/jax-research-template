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


def empirical_bernstein_ci(
    data: NDArray[np.floating], *, lower: float, upper: float, confidence: float = 0.95
) -> MeanCI:
    """Finite-sample empirical Bernstein interval for the mean of data bounded in [lower, upper], pointwise over columns."""
    array = np.asarray(data, dtype=np.float64)
    n_seeds = array.shape[0]
    if n_seeds < 2:
        raise ValueError(f"Need at least 2 samples for a Bernstein interval, got {n_seeds}")
    if not 0 < confidence < 1:
        raise ValueError(f"Confidence must be in (0, 1), got {confidence}")
    if not lower < upper:
        raise ValueError(f"lower must be below upper, got [{lower}, {upper}]")
    require_finite_array(array, "empirical_bernstein_ci data")
    if np.any((array < lower) | (array > upper)):
        raise ValueError(f"empirical_bernstein_ci data must lie in [{lower}, {upper}]")

    # Maurer & Pontil (2009), Theorem 4, two-sided at alpha/2 per tail
    log_term = np.log(4.0 / (1.0 - confidence))
    mean = array.mean(axis=0)
    variance = array.var(axis=0, ddof=1)
    half_width = np.sqrt(2.0 * variance * log_term / n_seeds) + 7.0 * (upper - lower) * log_term / (3.0 * (n_seeds - 1))
    return MeanCI(
        mean=mean,
        ci_low=np.maximum(lower, mean - half_width),
        ci_high=np.minimum(upper, mean + half_width),
        confidence=confidence,
    )


def betting_ci(
    data: NDArray[np.floating],
    *,
    lower: float,
    upper: float,
    confidence: float = 0.95,
    grid_size: int = 1000,
) -> MeanCI:
    """Hedged-capital betting interval (Waudby-Smith & Ramdas) for the mean of data bounded in [lower, upper], pointwise over columns."""
    array = np.asarray(data, dtype=np.float64)
    n_seeds = array.shape[0]
    if n_seeds < 2:
        raise ValueError(f"Need at least 2 samples for a betting interval, got {n_seeds}")
    if not 0 < confidence < 1:
        raise ValueError(f"Confidence must be in (0, 1), got {confidence}")
    if grid_size < 2:
        raise ValueError(f"grid_size must be at least 2, got {grid_size}")
    if not lower < upper:
        raise ValueError(f"lower must be below upper, got [{lower}, {upper}]")
    require_finite_array(array, "betting_ci data")
    if np.any((array < lower) | (array > upper)):
        raise ValueError(f"betting_ci data must lie in [{lower}, {upper}]")

    alpha = 1.0 - confidence
    x = ((array - lower) / (upper - lower)).reshape(n_seeds, -1)
    steps = np.arange(1, n_seeds + 1)[:, None]
    mu_hat = (0.5 + np.cumsum(x, axis=0)) / (steps + 1)
    sigma2 = (0.25 + np.cumsum((x - mu_hat) ** 2, axis=0)) / (steps + 1)
    sigma2_prev = np.concatenate([np.full((1, x.shape[1]), 0.25), sigma2[:-1]])
    lam = np.sqrt(2.0 * np.log(2.0 / alpha) / (n_seeds * sigma2_prev))

    grid = np.arange(grid_size + 1) / grid_size
    inv_mean = np.divide(0.5, grid, out=np.full_like(grid, np.inf), where=grid > 0)
    inv_complement = np.divide(0.5, 1.0 - grid, out=np.full_like(grid, np.inf), where=grid < 1)

    # Log space keeps the capital product from overflowing over many observations.
    log_plus = np.zeros((x.shape[1], grid.size))
    log_minus = np.zeros_like(log_plus)
    max_log_hedged = np.full_like(log_plus, -np.inf)
    excluded = np.zeros(log_plus.shape, dtype=bool)
    threshold = -np.log(alpha)
    for i in range(n_seeds):
        deviation = x[i][:, None] - grid
        bet = lam[i][:, None]
        log_plus += np.log1p(np.minimum(bet, inv_mean) * deviation)
        log_minus += np.log1p(-np.minimum(bet, inv_complement) * deviation)
        log_hedged = np.log(0.5) + np.maximum(log_plus, log_minus)
        excluded |= log_hedged >= threshold
        max_log_hedged = np.maximum(max_log_hedged, log_hedged)

    included = ~excluded
    has_included = included.any(axis=1)
    first = np.argmax(included, axis=1)
    last = grid.size - 1 - np.argmax(included[:, ::-1], axis=1)
    fallback = np.argmin(max_log_hedged, axis=1)
    low_idx = np.where(has_included, first, fallback)
    high_idx = np.where(has_included, last, fallback)

    # The grid only samples the true interval, so one grid step of padding keeps the result a superset.
    pad = 1.0 / grid_size
    width = upper - lower
    ci_low = np.clip(grid[low_idx] - pad, 0.0, 1.0) * width + lower
    ci_high = np.clip(grid[high_idx] + pad, 0.0, 1.0) * width + lower
    mean = array.mean(axis=0)
    if array.ndim == 1:
        return MeanCI(mean=mean, ci_low=ci_low[0], ci_high=ci_high[0], confidence=confidence)
    return MeanCI(mean=mean, ci_low=ci_low, ci_high=ci_high, confidence=confidence)
