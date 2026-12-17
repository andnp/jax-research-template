"""Normalized trace residuals for simulator calibration."""

from dataclasses import dataclass
from math import isfinite

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.sysid.comparison import TraceComparisonSpec
from process_control.sysid.comparison_arrays import prepare_trace_comparison
from process_control.sysid.trace import UniformTrace


@dataclass(frozen=True, slots=True)
class TraceResidualSpec:
    """Signal weights layered on top of a named trace comparison."""

    comparison: TraceComparisonSpec
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.weights) != len(self.comparison.pairs):
            raise ValueError("one residual weight is required per signal pair")
        if not all(isfinite(weight) and weight > 0.0 for weight in self.weights):
            raise ValueError("residual weights must be finite and positive")


@jax_dataclass
class TraceResidualArrays:
    """JAX pytree containing normalized residual rows and validity."""

    residual: jax.Array
    valid: jax.Array
    segment_id: jax.Array


@jax_dataclass
class TraceObjectiveArrays:
    """JAX pytree containing the scalar objective summary."""

    valid_count: jax.Array
    mean_squared_error: jax.Array
    defined: jax.Array


def replay_rmse_sum(
    errors: jax.Array,
    valid: jax.Array,
    *,
    failure_count: jax.Array,
) -> jax.Array:
    """Sum per-signal RMSEs for normalized replay errors, rejecting invalid fits.

    Search excludes the NaN result even when failed steps preserved finite held readings.
    """
    if errors.ndim != 2 or errors.shape[1] == 0 or valid.shape != errors.shape:
        raise ValueError("errors and valid must have matching (time, signal) shapes")
    if not jnp.issubdtype(errors.dtype, jnp.floating):
        raise TypeError("errors must have a floating-point dtype")
    if valid.dtype != jnp.bool_:
        raise TypeError("valid must have boolean dtype")
    if failure_count.ndim != 0 or not jnp.issubdtype(failure_count.dtype, jnp.integer):
        raise TypeError("failure_count must be a scalar integer array")
    counts = jnp.sum(valid, axis=0)
    squared = jnp.where(valid, errors**2, 0.0)
    rmse = jnp.sqrt(jnp.sum(squared, axis=0) / jnp.maximum(counts, 1))
    score = jnp.sum(rmse)
    defined = (failure_count == 0) & jnp.all(counts > 0) & jnp.isfinite(score)
    return jnp.where(defined, score, jnp.asarray(jnp.nan, dtype=errors.dtype))


# least_squares optimizes this raw, fixed-shape residual vector directly
# (never summarize_trace_residuals' masked objective below), so an invalid
# cell must read as a bad fit, not a neutral zero — otherwise a candidate
# that diverges to NaN on an entire signal can look like a perfect fit to
# the optimizer instead of the worst possible one. Comfortably larger than
# any normalized in-fit residual this project has observed (the largest,
# for a poorly-fit "efficiency" signal, was ~3.7).
_INVALID_ROW_PENALTY = 10.0


def trace_residuals(
    reference: UniformTrace,
    candidate: UniformTrace,
    spec: TraceResidualSpec,
) -> TraceResidualArrays:
    """Build weighted normalized residuals, penalizing invalid samples."""
    aligned = prepare_trace_comparison(reference, candidate, spec.comparison)
    scales = jnp.asarray(
        [pair.normalization_scale or 1.0 for pair in spec.comparison.pairs],
        dtype=jnp.float32,
    )
    weights = jnp.asarray(spec.weights, dtype=jnp.float32)
    safe_reference = jnp.where(aligned.valid, aligned.reference, 0.0)
    safe_candidate = jnp.where(aligned.valid, aligned.candidate, 0.0)
    fitted_residual = (safe_candidate - safe_reference) / scales
    residual = jnp.where(aligned.valid, fitted_residual, _INVALID_ROW_PENALTY)
    return TraceResidualArrays(
        residual=residual * jnp.sqrt(weights),
        valid=aligned.valid,
        segment_id=aligned.segment_id,
    )


# A candidate that diverges (e.g. to NaN) on every row of one signal pair
# while others stay finite would otherwise silently drop that pair from the
# objective entirely instead of being penalized for it, since invalid rows
# contribute zero to both the numerator and the valid_count denominator —
# letting an optimizer "win" by making inconvenient signals disappear.
_MIN_SIGNAL_VALID_FRACTION = 0.99


def summarize_trace_residuals(residuals: TraceResidualArrays) -> TraceObjectiveArrays:
    """Summarize valid residuals as a stable scalar calibration objective."""
    valid_count = jnp.sum(residuals.valid, dtype=jnp.int32)
    safe_count = jnp.maximum(valid_count, 1).astype(jnp.float32)
    squared = jnp.where(residuals.valid, residuals.residual**2, 0.0)
    per_signal_valid_fraction = jnp.mean(residuals.valid.astype(jnp.float32), axis=0)
    fully_covered = jnp.all(per_signal_valid_fraction >= _MIN_SIGNAL_VALID_FRACTION)
    return TraceObjectiveArrays(
        valid_count=valid_count,
        mean_squared_error=jnp.sum(squared) / safe_count,
        defined=(valid_count > 0) & fully_covered,
    )
