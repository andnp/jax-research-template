"""Forecast a bound model from recorded history, optionally corrected by recent sensor bias."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.estimation.output_bias import CITATIONS, output_bias
from process_control.model import BoundModel, Params, StepStatus
from process_control.sysid.fidelity import align_predictions
from process_control.sysid.runner import (
    BoundReplayArrays,
    ReplayPolicy,
    captures_substeps,
    continue_bound_model,
    replay_bound_model,
)
from process_control.sysid.trace import SamplingKind, SignalRole, TraceSignal, UniformTrace

__all__ = ["CITATIONS", "Forecast", "forecast_from_history"]


@dataclass(frozen=True, slots=True)
class Forecast:
    """Open-loop future sensors, their recent bias, and the bias-corrected forecast; bias is None without correction."""

    sensors: tuple[str, ...]
    predicted: jax.Array
    bias: jax.Array | None
    corrected: jax.Array


def forecast_from_history(
    model: BoundModel,
    params: Params,
    key: jax.Array,
    history: UniformTrace,
    future_exogenous: Mapping[str, object],
    future_actions: Mapping[str, jax.Array],
    *,
    bias_window: int | None,
    policy: ReplayPolicy | None = None,
) -> Forecast:
    """Replay `history`, then run the same state open loop over the future rows.

    Predictions, past and future, are aligned as `align_predictions` aligns them, so a point sample at row i
    is the prediction from interval i-1 and bucket means start from the previous boundary. Sensor bias is the
    mean of recorded minus aligned predicted over the last `bias_window` history rows. Future inputs are used
    as given.
    """
    future_rows = next(iter(future_actions.values())).shape[0]
    if future_rows < 1:
        raise ValueError("forecast needs at least one future row; pass the future exogenous and action values")
    replay = replay_bound_model(model, params, history, key, policy=policy)
    future_sensors, future_status, _ = continue_bound_model(
        model,
        params,
        key,
        replay.final_handle,
        dict(future_exogenous),
        dict(future_actions),
        history.n_steps,
        future_rows,
        captures_substeps(history),
    )
    measured = _measured_sensors(history)
    sensors = tuple(name for name, _ in measured)
    predicted = jnp.stack(
        [_aligned_future(replay.arrays, future_sensors[name], future_status, name, item) for name, item in measured],
        axis=1,
    )
    if bias_window is None:
        return Forecast(sensors, predicted, None, predicted)

    observed, aligned, valid = _history_pairs(history, replay.arrays, measured)
    bias = output_bias(observed[-bias_window:], aligned[-bias_window:], valid[-bias_window:], bias_window).bias
    return Forecast(sensors, predicted, bias, predicted + bias)


def _measured_sensors(history: UniformTrace) -> tuple[tuple[str, TraceSignal], ...]:
    measured = tuple(
        (item.spec.target.removeprefix("sensor."), item)
        for item in history.schema.signals
        if item.spec.role is SignalRole.MEASUREMENT and item.spec.target and item.spec.target.startswith("sensor.")
    )
    if not measured:
        raise ValueError("history has no measurement signal targeting a model sensor; set target to 'sensor.<name>'")
    return measured


def _aligned_future(
    history: BoundReplayArrays,
    future: jax.Array,
    future_status: StepStatus,
    name: str,
    item: TraceSignal,
) -> jax.Array:
    """Future sensor values on the same basis as the historian, starting from the history's last boundary."""
    last = history.predicted_sensors[name][-1]
    if item.spec.sampling_kind is SamplingKind.BUCKET:
        aligned, _ = align_predictions(future, SamplingKind.BUCKET, last, future_status.substep_sensors[name])
        return aligned
    aligned, _ = align_predictions(jnp.concatenate((jnp.expand_dims(last, 0), future)), SamplingKind.POINT)
    return aligned[1:]


def _history_pairs(
    history: UniformTrace,
    arrays: BoundReplayArrays,
    measured: tuple[tuple[str, TraceSignal], ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    channels = history.channels
    observed: list[jax.Array] = []
    aligned_columns: list[jax.Array] = []
    valid_columns: list[jax.Array] = []
    for name, item in measured:
        substeps = arrays.status.substep_sensors[name] if item.spec.sampling_kind is SamplingKind.BUCKET else None
        aligned, aligned_mask = align_predictions(
            arrays.predicted_sensors[name],
            item.spec.sampling_kind,
            arrays.initial_sensors[name],
            substeps,
        )
        observed.append(channels[item.spec.name])
        aligned_columns.append(aligned)
        valid_columns.append(history.arrays.valid[:, item.offset] & aligned_mask)
    return jnp.stack(observed, axis=1), jnp.stack(aligned_columns, axis=1), jnp.stack(valid_columns, axis=1)
