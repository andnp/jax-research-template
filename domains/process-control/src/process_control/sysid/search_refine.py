"""Cross-entropy refinement and near-optimal parameter summaries."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from process_control.model import Params
from process_control.sysid.parameter_space import ParameterSpace
from process_control.sysid.search import SearchResult, SearchState, score_candidates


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
    generation_callback: Callable[[int, jax.Array, jax.Array, SearchState], None] | None = None,
    initial_state: SearchState | None = None,
) -> SearchResult:
    """Minimize a scalar objective with bounded cross-entropy sampling."""
    if population_size < 2 or iterations < 1:
        raise ValueError("population size must be at least two and iterations positive")
    if not 0.0 < elite_fraction <= 1.0 or not 0.0 <= smoothing < 1.0:
        raise ValueError("elite_fraction must be in (0, 1] and smoothing in [0, 1)")
    lower, upper = space.bounds
    if initial_state is None:
        mean = jnp.clip(space.encode(base), lower, upper)
        scale = (upper - lower) / 2.0
    else:
        mean = initial_state.mean
        scale = initial_state.scale
        key = initial_state.key
        if mean.shape != lower.shape or scale.shape != lower.shape:
            raise ValueError("initial CEM state must match the search space")
    elite_count = max(1, int(np.ceil(population_size * elite_fraction)))
    candidate_sets = []
    score_sets = []
    history = []
    for generation in range(iterations):
        key, sample_key = jax.random.split(key)
        noise = jax.random.normal(sample_key, (population_size, len(space.coordinates)))
        candidates = jnp.clip(mean + noise * scale, lower, upper)
        scores = score_candidates(space, base, candidates, objective)
        score_values = np.asarray(scores)
        finite_indices = np.flatnonzero(np.isfinite(score_values))
        if finite_indices.size == 0:
            candidate_sets.append(candidates)
            score_sets.append(scores)
            history.append(float("inf"))
            if generation_callback is not None:
                generation_callback(
                    generation + 1, candidates, scores, SearchState(key, mean, scale)
                )
            continue
        ordered_indices = finite_indices[np.argsort(score_values[finite_indices])]
        elite_indices = ordered_indices[: min(elite_count, len(ordered_indices))]
        elites = candidates[jnp.asarray(elite_indices)]
        mean = smoothing * mean + (1.0 - smoothing) * elites.mean(axis=0)
        scale = smoothing * scale + (1.0 - smoothing) * jnp.maximum(elites.std(axis=0), 1e-8)
        candidate_sets.append(candidates)
        score_sets.append(scores)
        history.append(float(np.min(score_values[finite_indices])))
        if generation_callback is not None:
            generation_callback(
                generation + 1, candidates, scores, SearchState(key, mean, scale)
            )
    candidates = jnp.concatenate(candidate_sets)
    scores = jnp.concatenate(score_sets)
    finite_scores = np.isfinite(np.asarray(scores))
    if not finite_scores.any():
        raise ValueError("cross-entropy search produced no finite candidate scores")
    best = int(np.flatnonzero(finite_scores)[np.argmin(np.asarray(scores)[finite_scores])])
    return SearchResult(
        candidates,
        scores,
        candidates[best],
        scores[best],
        tuple(history),
        SearchState(key, mean, scale),
    )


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
    finite_scores = np.isfinite(scores)
    if not finite_scores.any():
        raise ValueError("near-optimal selection requires at least one finite candidate score")
    best_score = scores[finite_scores].min()
    selected = vectors[finite_scores & (scores <= best_score + score_excess)]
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
