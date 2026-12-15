"""JAX-native execution of process-control traces through replay adapters."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.sysid.replay import (
    ReplayCase,
    ReplayEnvironmentFactory,
    ReplayResult,
    ReplayResultArrays,
    column_indices,
)
from process_control.sysid.trace import SignalSpec, UniformTrace


def _select_columns(
    values: jax.Array,
    specs: tuple[SignalSpec, ...],
    names: Sequence[str],
    rows: slice,
) -> jax.Array:
    selected = values[rows]
    indices = column_indices(specs, tuple(names))
    if not indices:
        return jnp.zeros((selected.shape[0], 0), dtype=selected.dtype)
    return selected[:, jnp.asarray(indices)]


def run_replay[StateT](
    case: ReplayCase,
    environment_factory: ReplayEnvironmentFactory[StateT],
) -> ReplayResult[StateT]:
    """Run one canonical trace through a benchmark-specific replay adapter.

    Required-sample validity and segment-boundary checks already happened at
    `ReplayCase` construction (eager, since they depend only on the static
    trace, never on this call's `environment_factory`) so this stays safe to
    call from inside a `jax.jit`-traced function.
    """
    control_specs = case.trace.schema.controls
    disturbance_specs = case.trace.schema.disturbances
    if case.required_controls is None or case.required_disturbances is None:
        raise RuntimeError("replay requirements were not initialized")
    required_controls = case.required_controls
    required_disturbances = case.required_disturbances

    controls = _select_columns(
        case.trace.arrays.controls,
        control_specs,
        required_controls,
        case.rows,
    )
    disturbances = _select_columns(
        case.trace.arrays.disturbances,
        disturbance_specs,
        required_disturbances,
        case.rows,
    )
    environment = environment_factory(case)
    keys = jax.random.split(jax.random.key(case.seed), case.horizon + 1)
    state, _ = environment.reset(keys[0])

    def scan_step(
        carry: tuple[StateT, jax.Array],
        item: tuple[jax.Array, jax.Array],
    ) -> tuple[
        tuple[StateT, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array, Mapping[str, jax.Array]],
    ]:
        state, active = carry
        action, key = item
        next_state, observation, reward, terminated, diagnostics = environment.step(
            state,
            action,
            key,
        )
        def select_active_state(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(active, new, old)

        next_state = jax.tree.map(select_active_state, next_state, state)
        observation = jnp.where(active, observation, jnp.zeros_like(observation))
        reward = jnp.where(active, reward, jnp.zeros_like(reward))
        terminated = active & terminated

        def zero_when_inactive(value: jax.Array) -> jax.Array:
            return jnp.where(active, value, jnp.zeros_like(value))

        diagnostics = jax.tree.map(zero_when_inactive, diagnostics)
        return (next_state, active & ~terminated), (observation, reward, terminated, diagnostics)

    (final_state, _), (observations, rewards, terminated, diagnostics) = jax.lax.scan(
        scan_step,
        (state, jnp.array(True)),
        (controls, keys[1:]),
    )
    arrays = ReplayResultArrays(
        time=case.trace.arrays.time[case.rows],
        controls=controls,
        disturbances=disturbances,
        observations=observations,
        rewards=rewards,
        terminated=terminated,
        truncated=jnp.zeros_like(terminated),
        diagnostics=diagnostics,
    )
    return ReplayResult(case=case, arrays=arrays, final_state=final_state)


@jax_dataclass
class BoundReplayArrays:
    """JAX pytree of aligned bound-model replay inputs and outputs.

    Predicted sensors are end-of-interval readings; recorded sensors summarize
    the corresponding half-open historian bucket starting at the trace time.
    """

    time: jax.Array
    exogenous: Mapping[str, object]
    actions: Mapping[str, jax.Array]
    predicted_sensors: Mapping[str, jax.Array]
    recorded_sensors: Mapping[str, jax.Array]
    status: StepStatus
    masks: Mapping[str, jax.Array]
    observed: jax.Array
    in_bounds: jax.Array


@dataclass(frozen=True, slots=True)
class BoundReplayResult:
    """Bound-model replay arrays and the final opaque model handle."""

    arrays: BoundReplayArrays
    final_handle: Handle


def replay_bound_model(
    model: BoundModel,
    params: Params,
    trace: UniformTrace,
    key: jax.Array,
    actions: Mapping[str, jax.Array] | None = None,
) -> BoundReplayResult:
    """Initialize and scan a bound model over every aligned trace interval."""
    exogenous = trace.arrays.exogenous
    expected_exogenous = {spec.name for spec in model.specs.exogenous}
    if set(exogenous) != expected_exogenous:
        raise ValueError("trace exogenous names must match the bound model Interface")
    selected_actions = trace.arrays.actions if actions is None else actions
    expected_actions = {spec.name for spec in model.specs.actions}
    if set(selected_actions) != expected_actions:
        raise ValueError("replay action names must match the bound model Interface")
    for name, values in selected_actions.items():
        if values.shape[0] != trace.n_steps:
            raise ValueError(f"action {name!r} must have one value per trace row")

    def first_row(value: jax.Array):
        return value[0]

    first_exogenous = jax.tree.map(first_row, exogenous)
    handle, _, _ = model.init(jax.random.fold_in(key, 0), params, first_exogenous)
    indices = jnp.arange(trace.n_steps, dtype=jnp.int32)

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
        )
        return next_handle, (sensors, status)

    final_handle, (predicted, status) = jax.lax.scan(
        scan_step,
        handle,
        (indices, exogenous, dict(selected_actions)),
    )
    arrays = BoundReplayArrays(
        time=trace.arrays.time,
        exogenous=exogenous,
        actions=selected_actions,
        predicted_sensors=predicted,
        recorded_sensors=trace.arrays.sensors,
        status=status,
        masks=trace.arrays.masks,
        observed=trace.arrays.valid,
        in_bounds=trace.arrays.in_bounds,
    )
    return BoundReplayResult(arrays=arrays, final_handle=final_handle)
