import jax

DISTURBANCE_DEMAND_SLUG = 1
DISTURBANCE_RAIN_STORM = 2
RAIN_STORM_FLOW_PER_MAGNITUDE = 10.0


def rain_storm_flow(flow: jax.Array, magnitude: jax.Array) -> jax.Array:
    return flow + magnitude * RAIN_STORM_FLOW_PER_MAGNITUDE
