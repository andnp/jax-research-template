from enum import IntEnum

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus


class EpisodeCause(IntEnum):
    CONTINUE = 0
    TIME_LIMIT = 1
    HELD_FAILURE = 2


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
        held_last_good=jnp.asarray(False),
    )


def status_info(status: StepStatus, time_limit: jax.Array) -> dict[str, jax.Array]:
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
        "terminal_cause": episode_cause(status, time_limit),
    }


def episode_cause(status: StepStatus, time_limit: jax.Array) -> jax.Array:
    held_failure = status.held_last_good | (status.integration_status != AdvanceStatus.SUCCESS)
    cause = jnp.where(held_failure, EpisodeCause.HELD_FAILURE, jnp.where(time_limit, EpisodeCause.TIME_LIMIT, EpisodeCause.CONTINUE))
    return cause.astype(jnp.int32)


def auto_reset[ObservationT, StateT](
    done: jax.Array,
    step_observation: ObservationT,
    step_state: StateT,
    reset_observation: ObservationT,
    reset_state: StateT,
):
    def reset(_: None):
        return reset_observation, reset_state

    def preserve(_: None):
        return step_observation, step_state

    return jax.lax.cond(
        done,
        reset,
        preserve,
        operand=None,
    )
