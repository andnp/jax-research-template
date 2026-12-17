"""Paired policy-screening score contracts."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class ScreeningDesign:
    """Joint model vectors, operating regimes, and deterministic scenario seeds."""

    vectors: jax.Array
    regimes: tuple[str, ...]
    seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        vectors = jnp.asarray(self.vectors)
        if vectors.ndim != 2 or 0 in vectors.shape or not bool(jnp.all(jnp.isfinite(vectors))):
            raise ValueError("vectors must be a nonempty finite two-dimensional array")
        if not self.regimes or any(not name.strip() for name in self.regimes):
            raise ValueError("regimes must contain nonblank names")
        if len(set(self.regimes)) != len(self.regimes):
            raise ValueError("regimes must be unique")
        if not self.seeds or any(
            isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1
            for seed in self.seeds
        ):
            raise ValueError("seeds must be unique uint32-range Python integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")


class RolloutScore(NamedTuple):
    """A policy score with failure and scalar constraint diagnostics."""

    score: jax.Array
    failure_code: jax.Array
    metrics: dict[str, jax.Array]

    @property
    def valid(self) -> jax.Array:
        """Return elementwise validity for scalar or batched rollout values."""
        valid = (self.failure_code == 0) & jnp.isfinite(self.score)
        for metric in self.metrics.values():
            valid = valid & jnp.isfinite(metric)
        return valid


type PolicyRollout = Callable[[str, jax.Array, jax.Array], RolloutScore]


class PairedScores(NamedTuple):
    """Scores for two policies evaluated on the same plant and scenario."""

    incumbent: RolloutScore
    candidate: RolloutScore

    @property
    def delta(self) -> jax.Array:
        """Return candidate minus incumbent, masking invalid or overflowing pairs."""
        delta = self.candidate.score - self.incumbent.score
        valid = self.incumbent.valid & self.candidate.valid & jnp.isfinite(delta)
        return jnp.where(valid, delta, jnp.nan)


def screen_policies(
    design: ScreeningDesign,
    *,
    incumbent: PolicyRollout,
    candidate: PolicyRollout,
) -> dict[str, PairedScores]:
    """Evaluate each rollout(regime, parameter_vector, scenario_key) on a matched grid.

    Each regime retains model rows and seed columns in design order.
    """
    keys = jax.vmap(jax.random.key)(jnp.asarray(design.seeds, dtype=jnp.uint32))

    def evaluate(regime: str, policy: PolicyRollout) -> RolloutScore:
        by_model = jax.vmap(
            jax.vmap(policy, in_axes=(None, None, 0)),
            in_axes=(None, 0, None),
        )
        scores = by_model(regime, design.vectors, keys)
        values = (scores.score, scores.failure_code, *scores.metrics.values())
        expected_shape = (design.vectors.shape[0], len(design.seeds))
        if any(value.shape != expected_shape for value in values):
            raise ValueError("batched rollout values must have model-by-seed shape")
        if not jnp.issubdtype(scores.score.dtype, jnp.floating):
            raise TypeError("rollout scores must have a floating-point dtype")
        if not jnp.issubdtype(scores.failure_code.dtype, jnp.integer):
            raise TypeError("failure codes must have an integer dtype")
        return scores

    return {
        regime: PairedScores(
            evaluate(regime, incumbent),
            evaluate(regime, candidate),
        )
        for regime in design.regimes
    }
