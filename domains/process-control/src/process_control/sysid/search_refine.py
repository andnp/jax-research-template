"""Cross-entropy refinement and near-optimal parameter summaries."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from process_control.model import Params
from process_control.sysid.parameter_space import ParameterSpace
from process_control.sysid.search import SearchResult, score_candidates


@dataclass(frozen=True, slots=True)
class RandomizationRange:
    """Empirical coordinate range among selected near-optimal parameter sets."""

    name: str
    lower: float
    upper: float
    sample_count: int


@dataclass(frozen=True, slots=True)
class NearOptimalResult:
    """Selected candidate vectors and evidence-derived randomization ranges."""

    vectors: jax.Array
    score_excess: float
    ranges: tuple[RandomizationRange, ...]


def cross_entropy_search(
    space: ParameterSpace,
    base: Params,
    objective: Callable[[Params], jax.Array],
    key: jax.Array,
    population_size: int,
    elite_fraction: float,
    iterations: int,
    smoothing: float = 0.7,
) -> SearchResult:
    """Minimize a scalar objective with bounded cross-entropy sampling."""
    if population_size < 2 or iterations < 1:
        raise ValueError("population size must be at least two and iterations positive")
    if not 0.0 < elite_fraction <= 1.0 or not 0.0 <= smoothing < 1.0:
        raise ValueError("elite_fraction must be in (0, 1] and smoothing in [0, 1)")
    lower, upper = space.bounds
    mean = jnp.clip(space.encode(base), lower, upper)
    scale = (upper - lower) / 2.0
    elite_count = max(1, int(np.ceil(population_size * elite_fraction)))
    candidate_sets = []
    score_sets = []
    history = []
    for _ in range(iterations):
        key, sample_key = jax.random.split(key)
        noise = jax.random.normal(sample_key, (population_size, len(space.coordinates)))
        candidates = jnp.clip(mean + noise * scale, lower, upper)
        scores = score_candidates(space, base, candidates, objective)
        elite_indices = np.argsort(np.asarray(scores))[:elite_count]
        elites = candidates[jnp.asarray(elite_indices)]
        mean = smoothing * mean + (1.0 - smoothing) * elites.mean(axis=0)
        scale = smoothing * scale + (1.0 - smoothing) * jnp.maximum(elites.std(axis=0), 1e-8)
        candidate_sets.append(candidates)
        score_sets.append(scores)
        history.append(float(jnp.min(scores)))
    candidates = jnp.concatenate(candidate_sets)
    scores = jnp.concatenate(score_sets)
    best = int(jnp.argmin(scores))
    return SearchResult(candidates, scores, candidates[best], scores[best], tuple(history))


def near_optimal_parameters(
    result: SearchResult,
    space: ParameterSpace,
    score_excess: float,
    quantiles: tuple[float, float],
) -> NearOptimalResult:
    """Select scored candidates within an explicit best-score excess."""
    if not np.isfinite(score_excess) or score_excess < 0.0:
        raise ValueError("score_excess must be finite and non-negative")
    low_q, high_q = quantiles
    if not 0.0 <= low_q <= high_q <= 1.0:
        raise ValueError("quantiles must be ordered within [0, 1]")
    scores = np.asarray(result.scores)
    vectors = np.asarray(result.candidates)
    selected = vectors[scores <= scores.min() + score_excess]
    ranges = tuple(
        RandomizationRange(
            coordinate.name,
            float(np.quantile(selected[:, index], low_q)),
            float(np.quantile(selected[:, index], high_q)),
            len(selected),
        )
        for index, coordinate in enumerate(space.coordinates)
    )
    return NearOptimalResult(jnp.asarray(selected), score_excess, ranges)
