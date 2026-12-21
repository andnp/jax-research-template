"""Setpoint step detection and step-response normalisation for historian traces."""

from typing import NamedTuple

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


def step_responses(
    values: jax.Array,
    setpoint: jax.Array,
    steps: jax.Array,
    leads: tuple[int, ...],
) -> jax.Array:
    """Normalise the change in values after each setpoint step at the given lags."""
    sp = setpoint.astype(jnp.result_type(float))
    signal = values.astype(sp.dtype)
    setpoint_change = sp - _shift(sp, -1, jnp.nan)
    baseline = _shift(signal, -1, jnp.nan)
    columns = [(_shift(signal, lead, jnp.nan) - baseline) / setpoint_change for lead in leads]
    response = jnp.stack(columns, axis=1)
    return jnp.where(jnp.asarray(steps, dtype=bool)[:, None], response, jnp.nan)


def median_step_response(
    values: jax.Array,
    setpoint: jax.Array,
    steps: jax.Array,
    leads: tuple[int, ...],
) -> jax.Array:
    """Return the median normalised response over all setpoint steps at each lag."""
    return jnp.nanmedian(step_responses(values, setpoint, steps, leads), axis=0)


class FirstOrderDeadTime(NamedTuple):
    """Gain, time constant, dead time and root-mean-square error of a fitted step response."""

    gain: jax.Array
    time_constant: jax.Array
    dead_time: jax.Array
    rmse: jax.Array


def _unit_response(lags: jax.Array, time_constant: jax.Array, dead_time: jax.Array) -> jax.Array:
    """Return the unit-gain first-order response, zero until the dead time has elapsed."""
    elapsed = jnp.maximum(lags - dead_time, 0.0)
    return 1.0 - jnp.exp(-elapsed / time_constant)


def _fit_grid_point(
    lags: jax.Array,
    response: jax.Array,
    mask: jax.Array,
    time_constant: jax.Array,
    dead_time: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve the least-squares gain for one grid point and return it with its rmse."""
    basis = _unit_response(lags, time_constant, dead_time) * mask
    power = jnp.sum(basis * basis)
    gain = jnp.where(power > 0.0, jnp.sum(basis * response) / jnp.where(power > 0.0, power, 1.0), 0.0)
    residual = (gain * basis - response) * mask
    rmse = jnp.sqrt(jnp.sum(residual * residual) / jnp.sum(mask))
    return gain, rmse


def fit_first_order_dead_time(
    lags: jax.Array,
    response: jax.Array,
    *,
    time_constants: jax.Array,
    dead_times: jax.Array,
) -> FirstOrderDeadTime:
    """Fit a first-order-plus-dead-time step response by grid search over time constant and dead time."""
    lag_values = lags.astype(jnp.result_type(float))
    finite = jnp.isfinite(response)
    mask = finite.astype(lag_values.dtype)
    observed = jnp.where(finite, response.astype(lag_values.dtype), 0.0)
    grid_tau, grid_theta = jnp.meshgrid(
        jnp.asarray(time_constants, dtype=lag_values.dtype),
        jnp.asarray(dead_times, dtype=lag_values.dtype),
        indexing="ij",
    )
    taus = grid_tau.ravel()
    thetas = grid_theta.ravel()
    gains, rmses = jax.vmap(_fit_grid_point, in_axes=(None, None, None, 0, 0))(lag_values, observed, mask, taus, thetas)
    best = jnp.argmin(rmses)
    return FirstOrderDeadTime(gains[best], taus[best], thetas[best], rmses[best])


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("Ljung, L.",),
        year=1999,
        title="System Identification: Theory for the User",
        venue="2nd ed., Prentice Hall. ISBN 0-13-656695-2",
        note="Indirect closed-loop identification, chapter 13",
    ),
    Citation(
        authors=("Seborg, D. E.", "Edgar, T. F.", "Mellichamp, D. A.", "Doyle, F. J."),
        year=2016,
        title="Process Dynamics and Control",
        venue="4th ed., Wiley. ISBN 978-1-119-28591-5",
        note="First-order-plus-dead-time step-response fitting",
    ),
)
