"""Paired policy-screening score contracts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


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
