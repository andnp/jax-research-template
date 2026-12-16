"""JAX-native replay of a bound process-control model over a uniform historian trace."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.model import BoundModel, Handle, Params, StepStatus
from process_control.sysid.trace import UniformTrace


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
