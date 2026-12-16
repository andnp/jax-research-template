"""Batched bounded parameter search for bound process models."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from scipy.stats import qmc

from process_control.model import Params
from process_control.sysid.parameter_space import ParameterSpace


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Scored candidate vectors and their objective history."""

    candidates: jax.Array
    scores: jax.Array
    best_vector: jax.Array
    best_score: jax.Array
    history: tuple[float, ...]


def sobol_candidates(space: ParameterSpace, count: int, seed: int = 0) -> jax.Array:
    """Generate deterministic Sobol points mapped to declared bounds."""
    if count < 1:
        raise ValueError("candidate count must be positive")
    lower, upper = space.bounds
    unit = qmc.Sobol(d=len(space.coordinates), scramble=True, seed=seed).random(count)
    return lower + jnp.asarray(unit) * (upper - lower)


def score_candidates(
    space: ParameterSpace,
    base: Params,
    candidates: jax.Array,
    objective: Callable[[Params], jax.Array],
) -> jax.Array:
    """Evaluate one scalar objective for each candidate Params pytree."""
    if candidates.ndim != 2 or candidates.shape[1] != len(space.coordinates):
        raise ValueError("candidates must have shape (count, coordinate_count)")

    def evaluate(vector: jax.Array) -> jax.Array:
        return objective(space.decode(base, vector))

    return jax.vmap(evaluate)(candidates)
