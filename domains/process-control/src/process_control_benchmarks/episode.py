from enum import IntEnum

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus


class EpisodeCause(IntEnum):
    CONTINUE = 0
    TIME_LIMIT = 1
    HELD_FAILURE = 2


def episode_cause(status: StepStatus, time_limit: jax.Array) -> jax.Array:
    held_failure = status.held_last_good | (status.integration_status != AdvanceStatus.SUCCESS)
    cause = jnp.where(held_failure, EpisodeCause.HELD_FAILURE, jnp.where(time_limit, EpisodeCause.TIME_LIMIT, EpisodeCause.CONTINUE))
    return cause.astype(jnp.int32)
