"""Causal alignment of native-rate process signals onto a uniform grid."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

import jax
import jax.numpy as jnp
import numpy as np

from process_control.sysid.trace import (
    SignalRole,
    SignalSeries,
    SignalSpec,
    TraceSchema,
    UniformTrace,
    UniformTraceArrays,
)


class ResamplingMethod(StrEnum):
    """Supported deterministic signal-alignment methods."""

    LAST = "last"
    BUCKET_LAST = "bucket_last"
    MEAN = "mean"
    LINEAR = "linear"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class ResamplingPolicy:
    """Alignment method and optional age/span limit for source samples."""

    method: ResamplingMethod
    max_gap: float | None = None

    def __post_init__(self) -> None:
        if self.max_gap is not None and self.max_gap <= 0.0:
            raise ValueError("max_gap must be positive when provided")
        if self.method is ResamplingMethod.LINEAR and self.max_gap is None:
            raise ValueError("linear resampling requires max_gap")


def default_policy(role: SignalRole) -> ResamplingPolicy:
    """Return the conservative policy associated with one process role."""
    if role is SignalRole.CONTROL:
        return ResamplingPolicy(ResamplingMethod.LAST)
    return ResamplingPolicy(ResamplingMethod.MEAN)


def canonicalize(
    signals: tuple[SignalSeries, ...],
    grid: jax.Array,
    sample_period: float,
    policies: Mapping[str, ResamplingPolicy] | None = None,
    bin_indices: jax.Array | None = None,
    time_ns: np.ndarray | None = None,
) -> UniformTrace:
    """Align native-rate signals onto a validated fixed-step trace."""
    if not signals:
        raise ValueError("at least one signal is required")
    grid = jnp.asarray(grid)
    if grid.ndim != 1 or grid.shape[0] == 0:
        raise ValueError("grid must be a non-empty vector")
    if not bool(jnp.all(jnp.isfinite(grid))):
        raise ValueError("grid timestamps must be finite")
    if time_ns is not None:
        period_ns = round(sample_period * 1_000_000_000)
        if (
            len(time_ns) != grid.shape[0]
            or time_ns.dtype.kind not in "iu"
            or sample_period * 1_000_000_000 != period_ns
            or not np.all(np.diff(time_ns) == period_ns)
        ):
            raise ValueError("UTC grid metadata must match the fixed-step grid")
    elif not bool(
        jnp.all(
            jnp.isclose(
                jnp.diff(grid),
                sample_period,
                rtol=0.0,
                atol=sample_period * 1e-9,
            )
        )
    ):
        raise ValueError("grid timestamps must use sample_period spacing")

    resolved_policies = policies or {}
    unknown = set(resolved_policies) - {signal.spec.name for signal in signals}
    if unknown:
        raise ValueError(f"policies refer to unknown signals: {sorted(unknown)}")
    if bin_indices is not None:
        bin_indices = jnp.asarray(bin_indices)
        first_time = signals[0].time
        if bin_indices.shape != first_time.shape or bin_indices.dtype.kind not in "iu":
            raise ValueError("bin_indices must be an integer vector matching source times")
        if any(
            signal.time.shape != first_time.shape or not bool(jnp.array_equal(signal.time, first_time))
            for signal in signals[1:]
        ):
            raise ValueError("explicit bin_indices require signals with shared timestamps")

    role_specs: dict[SignalRole, list[SignalSpec]] = {role: [] for role in SignalRole}
    results: dict[str, tuple[jax.Array, jax.Array, jax.Array]] = {}
    for signal in signals:
        role_specs[signal.spec.role].append(signal.spec)
        policy = resolved_policies.get(signal.spec.name, default_policy(signal.spec.role))
        if bin_indices is None:
            results[signal.spec.name] = resample_signal(signal, grid, sample_period, policy)

    schema = TraceSchema(
        controls=tuple(role_specs[SignalRole.CONTROL]),
        disturbances=tuple(role_specs[SignalRole.DISTURBANCE]),
        measurements=tuple(role_specs[SignalRole.MEASUREMENT]),
        actuators=tuple(role_specs[SignalRole.ACTUATOR]),
    )
    if bin_indices is not None:
        binned_results = _resample_binned(signals, grid.shape[0], bin_indices, resolved_policies)
        results.update(binned_results)
    role_values: dict[SignalRole, list[jax.Array]] = {role: [] for role in SignalRole}
    valid_columns: list[jax.Array] = []
    count_columns: list[jax.Array] = []
    for column in schema.signals:
        values, valid, count = results[column.spec.name]
        role_values[column.spec.role].append(values[:, None])
        valid_columns.append(valid[:, None])
        count_columns.append(count[:, None])
    valid = jnp.concatenate(valid_columns, axis=1)
    source_count = jnp.concatenate(count_columns, axis=1)
    trace_dtype = jnp.result_type(*(signal.values for signal in signals))
    complete = jnp.all(valid, axis=1)
    starts = ~complete & jnp.concatenate((jnp.array([True]), complete[:-1]))
    segment_id = jnp.cumsum(starts, dtype=jnp.int32)
    arrays = UniformTraceArrays(
        time=grid,
        controls=_stack_group(role_values[SignalRole.CONTROL], grid.shape[0], trace_dtype),
        disturbances=_stack_group(role_values[SignalRole.DISTURBANCE], grid.shape[0], trace_dtype),
        measurements=_stack_group(role_values[SignalRole.MEASUREMENT], grid.shape[0], trace_dtype),
        actuators=_stack_group(role_values[SignalRole.ACTUATOR], grid.shape[0], trace_dtype),
        valid=valid,
        source_count=source_count,
        segment_id=segment_id,
        in_bounds=jnp.ones_like(valid),
        masks={},
    )
    return UniformTrace(arrays=arrays, schema=schema, sample_period=sample_period, time_ns=time_ns)


def resample_signal(
    signal: SignalSeries,
    grid: jax.Array,
    sample_period: float,
    policy: ResamplingPolicy,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return aligned values, validity, and source counts for one signal."""
    if policy.method is ResamplingMethod.LAST:
        return _last(signal, grid, policy.max_gap)
    if policy.method is ResamplingMethod.BUCKET_LAST:
        return _bucket_last(signal, grid, sample_period)
    if policy.method is ResamplingMethod.MEAN:
        return _mean(signal, grid, sample_period)
    if policy.method is ResamplingMethod.LINEAR:
        return _linear(signal, grid, sample_period, policy.max_gap)
    return _invalid(signal, grid)


def fill_gaps(trace: UniformTrace) -> UniformTrace:
    """Fill invalid rows for replay while retaining source validity masks."""
    arrays = trace.arrays
    values = jnp.concatenate(
        (arrays.controls, arrays.disturbances, arrays.measurements, arrays.actuators), axis=1
    )
    filled = _fill_matrix(values, arrays.valid)
    role_values: dict[SignalRole, list[jax.Array]] = {role: [] for role in SignalRole}
    for column in trace.schema.signals:
        role_values[column.spec.role].append(filled[:, column.offset : column.offset + 1])
    next_arrays = replace(
        arrays,
        controls=_stack_group(role_values[SignalRole.CONTROL], values.shape[0], values.dtype),
        disturbances=_stack_group(role_values[SignalRole.DISTURBANCE], values.shape[0], values.dtype),
        measurements=_stack_group(role_values[SignalRole.MEASUREMENT], values.shape[0], values.dtype),
        actuators=_stack_group(role_values[SignalRole.ACTUATOR], values.shape[0], values.dtype),
    )
    return replace(trace, arrays=next_arrays)


def _fill_matrix(values: jax.Array, valid: jax.Array) -> jax.Array:
    if values.shape[1] == 0:
        return values
    steps = values.shape[0]
    rows = jnp.arange(steps, dtype=jnp.int32)[:, None]
    last_valid = jax.lax.associative_scan(
        jnp.maximum,
        jnp.where(valid, rows, -1),
        axis=0,
    )
    first_valid = jax.lax.associative_scan(
        jnp.minimum,
        jnp.where(valid, rows, steps),
        axis=0,
        reverse=True,
    )
    columns = jnp.arange(values.shape[1])[None, :]
    forward = values[jnp.maximum(last_valid, 0), columns]
    backward = values[jnp.minimum(first_valid, steps - 1), columns]
    return jnp.where(last_valid >= 0, forward, jnp.where(first_valid < steps, backward, values))


def _last(
    signal: SignalSeries,
    grid: jax.Array,
    max_gap: float | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    indices = jnp.searchsorted(signal.time, grid, side="right") - 1
    has_source = indices >= 0
    safe_indices = jnp.maximum(indices, 0)
    age = grid - signal.time[safe_indices]
    valid = has_source & signal.validity[safe_indices]
    if max_gap is not None:
        valid &= age <= max_gap
    values = jnp.where(valid, signal.values[safe_indices], jnp.nan)
    count = jnp.where(valid, 1, 0).astype(jnp.int32)
    return values, valid, count


def _mean(
    signal: SignalSeries,
    grid: jax.Array,
    sample_period: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    starts = jnp.searchsorted(signal.time, grid, side="left")
    ends = jnp.searchsorted(signal.time, grid + sample_period, side="left")
    valid_values = jnp.where(signal.validity, signal.values, 0.0)
    cumulative_values = jnp.concatenate((jnp.zeros(1), jnp.cumsum(valid_values)))
    cumulative_counts = jnp.concatenate(
        (jnp.zeros(1, dtype=jnp.int32), jnp.cumsum(signal.validity, dtype=jnp.int32))
    )
    counts = cumulative_counts[ends] - cumulative_counts[starts]
    sums = cumulative_values[ends] - cumulative_values[starts]
    valid = counts > 0
    values = jnp.where(valid, sums / jnp.maximum(counts, 1), jnp.nan)
    return values, valid, counts


def _bucket_last(
    signal: SignalSeries,
    grid: jax.Array,
    sample_period: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    bins = _float_bin_indices(signal.time, grid, sample_period)
    values, valid, count = _aggregate_bins(
        signal.values[:, None],
        signal.validity[:, None],
        bins,
        grid.shape[0],
        ResamplingMethod.BUCKET_LAST,
    )
    return values[:, 0], valid[:, 0], count[:, 0]


def _float_bin_indices(times: jax.Array, grid: jax.Array, sample_period: float) -> jax.Array:
    indices = jnp.searchsorted(grid, times, side="right") - 1
    safe_indices = jnp.clip(indices, 0, grid.shape[0] - 1)
    inside = (
        (indices >= 0)
        & (times >= grid[safe_indices])
        & (times < grid[safe_indices] + sample_period)
    )
    return jnp.where(inside, indices, -1).astype(jnp.int32)


def _aggregate_bins(
    values: jax.Array,
    valid: jax.Array,
    bin_indices: jax.Array,
    n_bins: int,
    method: ResamplingMethod,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    in_range = (bin_indices >= 0) & (bin_indices < n_bins)
    included = valid & in_range[:, None]
    safe_bins = jnp.clip(bin_indices, 0, n_bins - 1)
    n_columns = values.shape[1]
    if method is ResamplingMethod.MEAN:
        sums = jnp.zeros((n_bins, n_columns), dtype=values.dtype).at[safe_bins].add(
            jnp.where(included, values, 0.0)
        )
        counts = jnp.zeros((n_bins, n_columns), dtype=jnp.int32).at[safe_bins].add(
            included.astype(jnp.int32)
        )
        output_valid = counts > 0
        output = jnp.where(output_valid, sums / jnp.maximum(counts, 1), jnp.nan)
        return output, output_valid, counts
    if method is ResamplingMethod.BUCKET_LAST:
        source_rows = jnp.broadcast_to(jnp.arange(values.shape[0])[:, None], values.shape)
        last_rows = jnp.full((n_bins, n_columns), -1, dtype=jnp.int32).at[safe_bins].max(
            jnp.where(included, source_rows, -1)
        )
        output_valid = last_rows >= 0
        safe_rows = jnp.maximum(last_rows, 0)
        columns = jnp.arange(n_columns)[None, :]
        output = jnp.where(output_valid, values[safe_rows, columns], jnp.nan)
        return output, output_valid, output_valid.astype(jnp.int32)
    raise ValueError("integer-bin aggregation supports MEAN and BUCKET_LAST")


def _resample_binned(
    signals: tuple[SignalSeries, ...],
    n_bins: int,
    bin_indices: jax.Array,
    policies: Mapping[str, ResamplingPolicy],
) -> dict[str, tuple[jax.Array, jax.Array, jax.Array]]:
    source_values = jnp.stack([signal.values for signal in signals], axis=1)
    source_valid = jnp.stack([signal.validity for signal in signals], axis=1)
    results: dict[str, tuple[jax.Array, jax.Array, jax.Array]] = {}
    for method in (ResamplingMethod.MEAN, ResamplingMethod.BUCKET_LAST):
        columns = tuple(
            index
            for index, signal in enumerate(signals)
            if policies.get(signal.spec.name, default_policy(signal.spec.role)).method is method
        )
        if not columns:
            continue
        selected = jnp.asarray(columns)
        values, valid, count = _aggregate_bins(
            source_values[:, selected],
            source_valid[:, selected],
            bin_indices,
            n_bins,
            method,
        )
        for output_index, source_index in enumerate(columns):
            results[signals[source_index].spec.name] = (
                values[:, output_index],
                valid[:, output_index],
                count[:, output_index],
            )
    if len(results) != len(signals):
        raise ValueError("explicit bin_indices require MEAN or BUCKET_LAST policies")
    return results


def _linear(
    signal: SignalSeries,
    grid: jax.Array,
    sample_period: float,
    max_gap: float | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    right = jnp.searchsorted(signal.time, grid, side="left")
    right_exists = right < signal.time.shape[0]
    left = jnp.maximum(right - 1, 0)
    safe_right = jnp.minimum(right, signal.time.shape[0] - 1)
    left_time = signal.time[left]
    right_time = signal.time[safe_right]
    span = right_time - left_time
    bracketed = (
        right_exists
        & signal.validity[left]
        & signal.validity[safe_right]
        & (right_time <= grid + sample_period)
        & (span > 0.0)
    )
    if max_gap is not None:
        bracketed &= span <= max_gap
    exact = right_exists & jnp.isclose(
        right_time,
        grid,
        rtol=0.0,
        atol=sample_period * 1e-9,
    )
    valid = (bracketed | exact) & signal.validity[safe_right]
    weight = jnp.where(span > 0.0, (grid - left_time) / span, 0.0)
    interpolated = signal.values[left] + weight * (
        signal.values[safe_right] - signal.values[left]
    )
    values = jnp.where(valid, jnp.where(exact, signal.values[safe_right], interpolated), jnp.nan)
    count = jnp.where(valid, jnp.where(exact, 1, 2), 0).astype(jnp.int32)
    return values, valid, count


def _invalid(
    signal: SignalSeries,
    grid: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    indices = jnp.searchsorted(signal.time, grid, side="left")
    exists = indices < signal.time.shape[0]
    safe_indices = jnp.minimum(indices, signal.time.shape[0] - 1)
    valid = (
        exists
        & jnp.isclose(
            signal.time[safe_indices],
            grid,
            rtol=0.0,
            atol=1e-9,
        )
        & signal.validity[safe_indices]
    )
    values = jnp.where(valid, signal.values[safe_indices], jnp.nan)
    return values, valid, jnp.where(valid, 1, 0).astype(jnp.int32)


def _stack_group(groups: list[jax.Array], steps: int, dtype: np.dtype) -> jax.Array:
    if not groups:
        return jnp.empty((steps, 0), dtype=dtype)
    return jnp.concatenate(groups, axis=1).astype(dtype)
