import math
from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from process_control.conservation.continuity import inventory_residual


class ConservationCheck(NamedTuple):
    """Per-interval conservation residuals and the worst interval."""

    residual: jax.Array
    passed: jax.Array
    worst_abs_residual: jax.Array
    worst_index: jax.Array


def check_conservation(
    inventory: ArrayLike,
    transfers: Mapping[str, ArrayLike],
    *,
    valid: ArrayLike,
    atol: float,
) -> ConservationCheck:
    """Check inventory changes against signed, integrated interval transfers.

    Supply N+1 boundaries and N signed amounts per named transfer (positive in).
    Mark held or invalid intervals false in valid. Keep atol static under JIT.
    The worst index ranks absolute residuals independently of validity.
    """
    inventory_array = jnp.asarray(inventory)
    valid_array = jnp.asarray(valid)
    if inventory_array.ndim != 1 or inventory_array.shape[0] < 2:
        raise ValueError(f"inventory must be a vector with at least two boundaries, got {inventory_array.shape}")
    if valid_array.ndim != 1 or valid_array.shape != (inventory_array.shape[0] - 1,):
        raise ValueError("valid must have one entry per inventory interval")
    if valid_array.dtype != jnp.bool_:
        raise ValueError("valid must have boolean dtype")
    if not transfers:
        raise ValueError("at least one signed transfer is required")
    if not math.isfinite(atol) or atol < 0.0:
        raise ValueError("atol must be finite and non-negative")

    residual = inventory_residual(inventory_array[:-1], inventory_array[1:], **transfers)

    finite = jnp.isfinite(residual)
    passed = valid_array & finite & (jnp.abs(residual) <= atol)
    absolute = jnp.where(finite, jnp.abs(residual), jnp.inf)
    worst_index = jnp.argmax(absolute)
    return ConservationCheck(residual, passed, absolute[worst_index], worst_index)
