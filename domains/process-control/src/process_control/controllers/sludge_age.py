"""DWA-A 131 aerobic sludge age, following KA 2016 (63) Nr. 2 Sec. 4 and Kayser (1997), pp. 4-10–4-11."""

from collections.abc import Mapping
from math import isfinite

import jax
import jax.numpy as jnp

from process_control.control_slots.sources import Schedule

SAFETY_FACTOR = 1.6
MAXIMUM_GROWTH_RATE_AT_15_C_PER_DAY = 0.47
TEMPERATURE_BASE = 1.103


def dwa_a131_aerobic_sludge_age_days(temperature_c: float | jax.Array, process_factor: float) -> jax.Array:
    return process_factor * SAFETY_FACTOR / MAXIMUM_GROWTH_RATE_AT_15_C_PER_DAY * jnp.power(
        TEMPERATURE_BASE, 15.0 - jnp.asarray(temperature_c)
    )


def dwa_a131_wastage_schedule(
    process_factor: float,
    reference_q_w: float,
    reference_sludge_age_days: float,
    aerobic_volume_share: float,
    minimum_q_w: float,
    maximum_q_w: float,
) -> Schedule:
    values = (process_factor, reference_q_w, reference_sludge_age_days, aerobic_volume_share, minimum_q_w, maximum_q_w)
    if not all(isfinite(value) for value in values):
        raise ValueError("sludge-age schedule parameters must be finite")
    if process_factor <= 0.0 or reference_q_w <= 0.0 or reference_sludge_age_days <= 0.0:
        raise ValueError("process factor and reference values must be positive")
    if not 0.0 < aerobic_volume_share <= 1.0:
        raise ValueError("aerobic volume share must be in (0, 1]")
    if minimum_q_w > maximum_q_w:
        raise ValueError("minimum q_w must not exceed maximum q_w")

    def schedule(time: jax.Array, context: Mapping[str, jax.Array]) -> jax.Array:
        del time
        temperature = context["temperature"]
        aerobic_age = dwa_a131_aerobic_sludge_age_days(temperature, process_factor)
        target_total_age = aerobic_age / aerobic_volume_share
        return jnp.clip(reference_q_w * reference_sludge_age_days / target_total_age, minimum_q_w, maximum_q_w)

    return Schedule(schedule)
