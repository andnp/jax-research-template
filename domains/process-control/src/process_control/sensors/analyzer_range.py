"""An analyzer's measuring range: readings clip at its ends, so a reading at an end only bounds the true value."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp
from jax.typing import ArrayLike


@dataclass(frozen=True)
class AnalyzerRange:
    low: float
    high: float
    # Share of the span next to each end within which a reading counts as clipped; averaging a clipped
    # signal over a logging interval lands just inside the end.
    end_tolerance: float = 0.0
    # A floor at true zero reads a genuine absence, not a bound, when the measurand cannot go negative.
    censors_low: bool = True

    def __post_init__(self):
        if not (isfinite(self.low) and isfinite(self.high)) or self.low >= self.high:
            raise ValueError("analyzer ranges must be finite and increasing")
        if not 0.0 <= self.end_tolerance < 0.5:
            raise ValueError("end tolerance must be a share of the span below one half")

    def read(self, true_value: ArrayLike):
        return jnp.clip(true_value, self.low, self.high)

    def censored(self, reading: ArrayLike):
        """Whether each reading sits at an end of the range, where it bounds rather than measures the true value."""
        margin = self.end_tolerance * (self.high - self.low)
        value = jnp.asarray(reading)
        return ((value <= self.low + margin) & self.censors_low) | (value >= self.high - margin)
