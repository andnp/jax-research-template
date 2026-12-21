"""Setpoint step detection and step-response normalisation for historian traces."""

import jax
import jax.numpy as jnp

from process_control.citations import Citation


def _shift(values: jax.Array, offset: int, fill: float | bool) -> jax.Array:
    """Return the row at t + offset for each row t, with fill outside the array."""
    pad = abs(offset)
    filler = jnp.full(pad, fill, dtype=values.dtype)
    padded = jnp.concatenate((filler, values, filler))
    return padded[pad + offset : pad + offset + values.shape[0]]


def setpoint_steps(
    setpoint: jax.Array,
    valid: jax.Array,
    *,
    min_step: float,
    hold_before: int,
    hold_after: int,
) -> jax.Array:
    """Flag rows where a setpoint jumps and holds steady for the declared windows."""
    sp = setpoint.astype(jnp.result_type(float))
    previous = _shift(sp, -1, jnp.nan)
    is_step = jnp.abs(sp - previous) > min_step
    steady_before = jnp.ones(sp.shape, dtype=bool)
    for lag in range(1, hold_before + 1):
        steady_before = steady_before & (_shift(sp, -lag, jnp.nan) == previous)
    steady_after = jnp.ones(sp.shape, dtype=bool)
    for lead in range(1, hold_after + 1):
        steady_after = steady_after & (_shift(sp, lead, jnp.nan) == sp)
    row_valid = jnp.asarray(valid, dtype=bool)
    window_valid = jnp.ones(sp.shape, dtype=bool)
    for offset in range(-hold_before, hold_after + 1):
        window_valid = window_valid & _shift(row_valid, offset, False)
    return is_step & steady_before & steady_after & window_valid


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("Ljung, L.",),
        year=1999,
        title="System Identification: Theory for the User",
        venue="2nd ed., Prentice Hall. ISBN 0-13-656695-2",
        note="Indirect closed-loop identification, chapter 13",
    ),
)
