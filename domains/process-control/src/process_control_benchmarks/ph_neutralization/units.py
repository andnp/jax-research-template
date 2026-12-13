import jax
import jax.numpy as jnp

from process_control_benchmarks.ph_neutralization.config import (
    HOURS_PER_MINUTE,
    LITRES_PER_CUBIC_METRE,
)


def flow_lpm_to_m3h(flow_l_per_minute: jax.Array) -> jax.Array:
    flow_l_per_minute = jnp.asarray(flow_l_per_minute)
    hours_per_minute = jnp.asarray(HOURS_PER_MINUTE, dtype=flow_l_per_minute.dtype)
    litres_per_cubic_metre = jnp.asarray(LITRES_PER_CUBIC_METRE, dtype=flow_l_per_minute.dtype)
    return flow_l_per_minute / (hours_per_minute * litres_per_cubic_metre)
