"""JAX-native replay of a bound process-control model over a uniform historian trace."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from math import isclose, isfinite

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.sysid.trace import SamplingKind, UniformTrace
from process_control.unit_registry import SECONDS_PER_HOUR


@jax_dataclass
class BoundReplayArrays:
    """JAX pytree of aligned bound-model replay inputs and outputs.

    `time` marks each interval's start boundary. Exogenous row i drives the interval beginning there,
    and its predicted sensor is sampled at the interval end. Recorded sensor row i remains at its
    historian timestamp, so a point sample at the end boundary aligns with prediction row i-1. The last
    prediction extends beyond the final trace timestamp and has no matching point sample. Bucket
    traces also retain nominal-substep sensor readings in `status.substep_sensors`.
    """

    time: jax.Array
    exogenous: Mapping[str, object]
    actions: Mapping[str, jax.Array]
    initial_sensors: Mapping[str, jax.Array]
    predicted_sensors: Mapping[str, jax.Array]
    recorded_sensors: Mapping[str, jax.Array]
    status: StepStatus
    masks: Mapping[str, jax.Array]
    observed: jax.Array
    in_bounds: jax.Array
    failure_count: jax.Array
    held_failure_count: jax.Array
    sensor_invalid_count: jax.Array
    exogenous_invalid_count: jax.Array
    clipped_counts: Mapping[str, jax.Array]


@dataclass(frozen=True, slots=True)
class BoundReplayResult:
    """Bound-model replay arrays and the final opaque model handle."""

    arrays: BoundReplayArrays
    final_handle: Handle


@dataclass(frozen=True, slots=True)
class ReplayAction:
    """Map logged control signals into one model action per trace row."""

    action: str
    setpoint_channel: str | None = None
    mode_channel: str | None = None
    manual_mode: int | None = None
    manual_output_channel: str | None = None

    def __post_init__(self) -> None:
        if not self.action:
            raise ValueError("replay action name must not be empty")
        manual_fields = (self.mode_channel, self.manual_mode, self.manual_output_channel)
        if any(value is not None for value in manual_fields) and not all(
            value is not None for value in manual_fields
        ):
            raise ValueError("manual replay forcing requires mode, code, and output channels")
        if self.setpoint_channel is None and self.manual_output_channel is None:
            raise ValueError("replay action requires a setpoint or manual output channel")


@dataclass(frozen=True, slots=True)
class ReplayClip:
    """Evidence-backed input clip for an action or exogenous field."""

    path: tuple[str, ...]
    low: float
    high: float

    def __post_init__(self) -> None:
        if len(self.path) < 2 or self.path[0] not in ("action", "exogenous"):
            raise ValueError("clip path must target an action or exogenous field")
        if not isfinite(self.low) or not isfinite(self.high) or self.low > self.high:
            raise ValueError("clip bounds must be finite and ordered")


@dataclass(frozen=True, slots=True)
class ReplayPolicy:
    """Per-row setpoint/manual forcing and explicit input clips."""

    actions: tuple[ReplayAction, ...] = ()
    clips: tuple[ReplayClip, ...] = ()

    def __post_init__(self) -> None:
        action_names = tuple(item.action for item in self.actions)
        clip_paths = tuple(item.path for item in self.clips)
        if len(set(action_names)) != len(action_names) or len(set(clip_paths)) != len(clip_paths):
            raise ValueError("replay action names and clip paths must be unique")


@dataclass(frozen=True, slots=True)
class ReplayInputs:
    """Prepared row-aligned actions, exogenous values, and clip counts."""

    exogenous: Mapping[str, object]
    actions: Mapping[str, jax.Array]
    clipped_counts: Mapping[str, jax.Array]


@dataclass(frozen=True, slots=True)
class ReplayFailureCounts:
    """Union and category counts for replay statuses."""

    total: jax.Array
    held: jax.Array
    sensor_invalid: jax.Array
    exogenous_invalid: jax.Array


def replay_bound_model(
    model: BoundModel,
    params: Params,
    trace: UniformTrace,
    key: jax.Array,
    actions: Mapping[str, jax.Array] | None = None,
    policy: ReplayPolicy | None = None,
    exogenous: Mapping[str, object] | None = None,
) -> BoundReplayResult:
    """Scan one model interval per trace row using that row's exogenous values.

    Predicted sensors are sampled after each interval. Recorded sensor values remain attached to the
    historian boundary timestamps, so compare a point-sampled prediction at row i with recorded sensor
    row i + 1. Bucket traces request sensor readings at each nominal substep boundary. The final
    prediction has no corresponding point sample unless the historian includes the next boundary.

    The trace sample period is in seconds and is converted to hours to match the model's control period.
    """
    sample_period_hours = trace.sample_period / SECONDS_PER_HOUR
    if not isclose(sample_period_hours, model.control_period, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"historian sample_period {trace.sample_period:g} s does not match "
            f"model control_period {model.control_period:g} h"
        )
    selected_exogenous = trace.arrays.exogenous if exogenous is None else exogenous
    expected_exogenous = {spec.name for spec in model.specs.exogenous}
    if set(selected_exogenous) != expected_exogenous:
        raise ValueError("trace exogenous names must match the bound model Interface")
    selected_actions = trace.arrays.actions if actions is None else actions
    expected_actions = {spec.name for spec in model.specs.actions}
    if set(selected_actions) != expected_actions:
        raise ValueError("replay action names must match the bound model Interface")
    for name, values in selected_actions.items():
        if values.shape[0] != trace.n_steps:
            raise ValueError(f"action {name!r} must have one value per trace row")
    replay_inputs = prepare_replay_inputs(
        trace,
        selected_actions,
        ReplayPolicy() if policy is None else policy,
        exogenous=selected_exogenous,
    )
    selected_actions = replay_inputs.actions
    exogenous = replay_inputs.exogenous
    capture_substeps = captures_substeps(trace)

    initial_sensors, predicted, status, final_handle = _replay_scan(
        model,
        params,
        key,
        dict(exogenous),
        dict(selected_actions),
        trace.n_steps,
        capture_substeps,
    )
    failures = count_replay_failures(status)
    arrays = BoundReplayArrays(
        time=trace.arrays.time,
        exogenous=exogenous,
        actions=selected_actions,
        initial_sensors=initial_sensors,
        predicted_sensors=predicted,
        recorded_sensors=trace.arrays.sensors,
        status=status,
        masks=trace.arrays.masks,
        observed=trace.arrays.valid,
        in_bounds=trace.arrays.in_bounds,
        failure_count=failures.total,
        held_failure_count=failures.held,
        sensor_invalid_count=failures.sensor_invalid,
        exogenous_invalid_count=failures.exogenous_invalid,
        clipped_counts=replay_inputs.clipped_counts,
    )
    return BoundReplayResult(arrays=arrays, final_handle=final_handle)


def captures_substeps(trace: UniformTrace) -> bool:
    """Whether bucket measurements need nominal-substep sensor readings."""
    return any(signal.sampling_kind is SamplingKind.BUCKET for signal in trace.schema.measurements)


def _scan_rows(
    model: BoundModel,
    params: Params,
    key: jax.Array,
    handle: Handle,
    exogenous: dict[str, object],
    actions: dict[str, jax.Array],
    start: int,
    n_steps: int,
    capture_substeps: bool,
) -> tuple[dict[str, jax.Array], StepStatus, Handle]:
    indices = start + jnp.arange(n_steps, dtype=jnp.int32)

    def scan_step(
        current: Handle,
        item: tuple[jax.Array, dict[str, object], dict[str, jax.Array]],
    ) -> tuple[Handle, tuple[dict[str, jax.Array], StepStatus]]:
        index, row_exogenous, row_actions = item
        next_handle, sensors, status = model.step(
            current,
            row_actions,
            row_exogenous,
            jax.random.fold_in(key, index + 1),
            params,
            capture_substeps=capture_substeps,
        )
        return next_handle, (sensors, status)

    final_handle, (predicted, status) = jax.lax.scan(scan_step, handle, (indices, exogenous, actions))
    return predicted, status, final_handle


@partial(jax.jit, static_argnames=("model", "n_steps", "capture_substeps"))
def _replay_scan(
    model: BoundModel,
    params: Params,
    key: jax.Array,
    exogenous: dict[str, object],
    actions: dict[str, jax.Array],
    n_steps: int,
    capture_substeps: bool,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], StepStatus, Handle]:
    """Compile the replay scan once per model, shape and capture mode; models hash by identity."""

    def first_row(value: jax.Array) -> jax.Array:
        return value[0]

    first_exogenous = jax.tree.map(first_row, exogenous)
    handle, initial_sensors, _ = model.init(jax.random.fold_in(key, 0), params, first_exogenous)
    predicted, status, final_handle = _scan_rows(
        model, params, key, handle, exogenous, actions, 0, n_steps, capture_substeps
    )
    return initial_sensors, predicted, status, final_handle


@partial(jax.jit, static_argnames=("model", "n_steps", "capture_substeps"))
def continue_bound_model(
    model: BoundModel,
    params: Params,
    key: jax.Array,
    handle: Handle,
    exogenous: dict[str, object],
    actions: dict[str, jax.Array],
    start: int,
    n_steps: int,
    capture_substeps: bool,
) -> tuple[dict[str, jax.Array], StepStatus, Handle]:
    """Step an existing handle over new rows, keying each row as if it followed `start` history rows."""
    return _scan_rows(model, params, key, handle, exogenous, actions, start, n_steps, capture_substeps)


def prepare_replay_inputs(
    trace: UniformTrace,
    actions: Mapping[str, jax.Array],
    policy: ReplayPolicy,
    exogenous: Mapping[str, object] | None = None,
) -> ReplayInputs:
    """Apply timestamped logged actions and declared clips to replay inputs."""
    selected_actions = _apply_action_policy(trace, actions, policy)
    exogenous, selected_actions, clipped_counts = _apply_clips(
        trace.arrays.exogenous if exogenous is None else exogenous,
        selected_actions,
        policy.clips,
    )
    return ReplayInputs(exogenous, selected_actions, clipped_counts)


def count_replay_failures(status: StepStatus) -> ReplayFailureCounts:
    """Count held, invalid-sensor, and invalid-exogenous rows independently."""
    held = status.held_last_good
    sensor_invalid = ~status.sensors_valid
    exogenous_invalid = ~status.exogenous_valid
    return ReplayFailureCounts(
        jnp.sum(held | sensor_invalid | exogenous_invalid),
        jnp.sum(held),
        jnp.sum(sensor_invalid),
        jnp.sum(exogenous_invalid),
    )


def _apply_action_policy(
    trace: UniformTrace,
    actions: Mapping[str, jax.Array],
    policy: ReplayPolicy,
) -> dict[str, jax.Array]:
    channels = trace.channels
    result = dict(actions)
    for rule in policy.actions:
        if rule.action not in result:
            raise ValueError(f"replay action {rule.action!r} is absent from the model Interface")
        if rule.setpoint_channel is not None:
            if rule.setpoint_channel not in channels:
                raise ValueError(f"unknown setpoint channel {rule.setpoint_channel!r}")
            result[rule.action] = channels[rule.setpoint_channel]
        if rule.manual_output_channel is not None and rule.mode_channel is not None:
            if rule.manual_output_channel not in channels or rule.mode_channel not in channels:
                raise ValueError("manual mode and output channels must exist in the trace")
            mode = jnp.asarray(channels[rule.mode_channel] == rule.manual_mode)
            manual_output = channels[rule.manual_output_channel]
            action = result[rule.action]
            expanded_mode = mode.reshape(mode.shape + (1,) * (action.ndim - 1))
            result[rule.action] = jnp.where(expanded_mode, manual_output, action)
    return result


def _apply_clips(
    exogenous: Mapping[str, object],
    actions: Mapping[str, jax.Array],
    clips: tuple[ReplayClip, ...],
) -> tuple[dict[str, object], dict[str, jax.Array], dict[str, jax.Array]]:
    selected_exogenous = dict(exogenous)
    selected_actions = dict(actions)
    counts: dict[str, jax.Array] = {}
    for clip in clips:
        if clip.path[0] == "action":
            if len(clip.path) != 2 or clip.path[1] not in selected_actions:
                raise ValueError(f"clip target {'/'.join(clip.path)} is absent from replay actions")
            values = selected_actions[clip.path[1]]
            clipped = jnp.clip(values, clip.low, clip.high)
            selected_actions[clip.path[1]] = clipped
            count = jnp.sum(values != clipped)
        else:
            selected_exogenous, count = _clip_nested(
                selected_exogenous, clip.path[1:], clip.low, clip.high
            )
        counts["/".join(clip.path)] = count
    return selected_exogenous, selected_actions, counts


def _clip_nested(
    mapping: Mapping[str, object],
    path: tuple[str, ...],
    low: float,
    high: float,
) -> tuple[dict[str, object], jax.Array]:
    key = path[0]
    if key not in mapping:
        raise ValueError(f"clip target {key!r} is absent from replay inputs")
    result = dict(mapping)
    value = mapping[key]
    if len(path) == 1:
        values = jnp.asarray(value)
        clipped = jnp.clip(values, low, high)
        result[key] = clipped
        return result, jnp.sum(values != clipped)
    if not isinstance(value, Mapping):
        raise ValueError(f"clip path {key!r} must name a nested mapping")
    clipped_value, count = _clip_nested(value, path[1:], low, high)
    result[key] = clipped_value
    return result, count
