"""Paired policy-screening score contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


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


@dataclass(frozen=True, slots=True)
class RegimeSummary:
    """Host-side aggregate for one regime's matched policy scores."""

    valid_pairs: int
    invalid_pairs: int
    model_deltas: tuple[float | None, ...]
    mean_delta: float | None
    worst_delta: float | None
    win_fraction: float | None


def has_rank_reversal(deltas: tuple[float | None, ...]) -> bool:
    """Return whether complete model deltas contain both strict wins and losses."""
    values = tuple(value for value in deltas if value is not None)
    return any(value > 0.0 for value in values) and any(value < 0.0 for value in values)


def reversing_models(summaries: Mapping[str, RegimeSummary]) -> tuple[int, ...]:
    """Return model indices whose policy ranking reverses across regimes."""
    rows = (summary.model_deltas for summary in summaries.values())
    return tuple(
        index
        for index, deltas in enumerate(zip(*rows, strict=True))
        if has_rank_reversal(deltas)
    )


def summarize_regime(scores: PairedScores) -> RegimeSummary:
    """Summarize only models with complete seed-paired policy scores."""
    delta = np.asarray(scores.delta, dtype=np.float64)
    valid = np.isfinite(delta)
    means = delta.mean(axis=1)
    complete = valid.all(axis=1)
    matched = means[complete]
    model_deltas = tuple(
        float(value) if ok else None for value, ok in zip(means, complete, strict=True)
    )
    return RegimeSummary(
        int(valid.sum()),
        int((~valid).sum()),
        model_deltas,
        float(matched.mean()) if matched.size else None,
        float(matched.min()) if matched.size else None,
        float((matched > 0.0).mean()) if matched.size else None,
    )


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
