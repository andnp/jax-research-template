"""Slow, bounded parameter drift for continuing runs, which never reset and so cannot randomize between episodes."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class SlowDrift:
    """Independent stationary Ornstein–Uhlenbeck excursions of unit spread, one per drifting parameter."""

    persistence: jax.Array  # per-step autocorrelation, exp(-1 / timescale in steps)


def slow_drift(timescale_steps: Sequence[float]):
    return SlowDrift(jnp.exp(-1.0 / jnp.asarray(timescale_steps)))


def drift_reset(drift: SlowDrift, key: jax.Array):
    """Excursions drawn from the stationary distribution, so a run starts already drifted."""
    return jax.random.normal(key, drift.persistence.shape)


def drift_step(drift: SlowDrift, excursion: jax.Array, key: jax.Array):
    noise = jax.random.normal(key, excursion.shape)
    return drift.persistence * excursion + jnp.sqrt(1.0 - drift.persistence**2) * noise


def bounded_around(centre: jax.Array, excursion: jax.Array, low: jax.Array, high: jax.Array):
    """`centre` moved toward one bound by tanh(excursion) of its distance to it: never outside, exactly `centre` at zero."""
    return centre + jnp.where(excursion > 0, high - centre, centre - low) * jnp.tanh(excursion)
