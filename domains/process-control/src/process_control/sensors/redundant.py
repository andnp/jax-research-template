from enum import StrEnum

import jax
import jax.numpy as jnp


class SensorSelection(StrEnum):
    AVERAGE = "average"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"


def select_redundant_measurement(values: jax.Array, selection: SensorSelection) -> jax.Array:
    if values.ndim < 1 or values.shape[0] < 1:
        raise ValueError("redundant measurements need at least one sensor value")
    match selection:
        case SensorSelection.AVERAGE:
            return jnp.mean(values, axis=0)
        case SensorSelection.MINIMUM:
            return jnp.min(values, axis=0)
        case SensorSelection.MAXIMUM:
            return jnp.max(values, axis=0)
