"""Reads the per-interval status flags that a build's step reports."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp

STATUS_FLAGS = ("held", "sensors_valid", "exogenous_valid", "plant_valid")


def missing_status_flags(*statuses: Mapping[str, jax.Array]) -> list[str]:
    """Flags absent from at least one status mapping, sorted."""
    return sorted(flag for flag in STATUS_FLAGS if any(flag not in status for status in statuses))


def interval_counts(*statuses: Mapping[str, jax.Array]) -> tuple[int, int, int]:
    """Held, invalid and failed interval counts summed over the status mappings."""
    held = invalid = failed = 0
    for status in statuses:
        held += int(jnp.sum(status["held"]))
        invalid += int(jnp.sum(~(status["sensors_valid"] & status["exogenous_valid"])))
        failed += int(jnp.sum(~status["plant_valid"]))
    return held, invalid, failed


def interval_failure(held: int, invalid: int, failed: int) -> str | None:
    """Reason text when any interval was held, invalid or failed, otherwise None."""
    if held or invalid or failed:
        return f"{held} held, {invalid} invalid and {failed} failed intervals"
    return None
