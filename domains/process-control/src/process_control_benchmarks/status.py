import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus


def initial_status() -> StepStatus:
    return StepStatus(
        integration_status=jnp.asarray(AdvanceStatus.SUCCESS, dtype=jnp.int32),
        reason=jnp.asarray(0, dtype=jnp.int32),
        event_index=jnp.asarray(-1, dtype=jnp.int32),
        completed_time_h=jnp.asarray(0.0),
        retries=jnp.asarray(0, dtype=jnp.int32),
        segments=jnp.asarray(0, dtype=jnp.int32),
        location_iterations=jnp.asarray(0, dtype=jnp.int32),
        transitions=jnp.asarray(0, dtype=jnp.int32),
        plant_valid=jnp.asarray(True),
        sensors_valid=jnp.asarray(True),
        exogenous_valid=jnp.asarray(True),
        exogenous_in_range=jnp.asarray(True),
        held_last_good=jnp.asarray(False),
    )


def status_info(status: StepStatus) -> dict[str, jax.Array]:
    return {
        "integration_status": status.integration_status,
        "reason": status.reason,
        "event_index": status.event_index,
        "completed_time_h": status.completed_time_h,
        "retries": status.retries,
        "segments": status.segments,
        "location_iterations": status.location_iterations,
        "transitions": status.transitions,
        "held_last_good": status.held_last_good,
        "plant_valid": status.plant_valid,
        "sensors_valid": status.sensors_valid,
        "exogenous_valid": status.exogenous_valid,
        "exogenous_in_range": status.exogenous_in_range,
        **{f"action_clipped/{name}": clipped for name, clipped in status.action_clipped.items()},
    }
