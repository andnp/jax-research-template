"""Cycle fraction from a discrete step count and its period."""

import jax


def diurnal_phase(step_count: jax.Array, period_steps: int | jax.Array, divisor: int | jax.Array):
    return (step_count % period_steps) / divisor
