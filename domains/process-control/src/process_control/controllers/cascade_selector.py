import jax
import jax.numpy as jnp


def select_cascade_setpoint(
    operator_setpoint: jax.Array,
    agent_setpoint: jax.Array,
    mode: jax.Array,
    operator_mode_value: int,
    agent_mode_value: int,
) -> jax.Array:
    return jnp.where(
        mode == agent_mode_value,
        agent_setpoint,
        jnp.where(mode == operator_mode_value, operator_setpoint, jnp.nan),
    )
