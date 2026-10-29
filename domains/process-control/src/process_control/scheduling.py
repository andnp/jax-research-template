"""Pure scheduling primitives for sampled process signals."""

import jax
import jax.numpy as jnp


def periodic_event(step: jax.Array, period_steps: int, phase_steps: int = 0) -> jax.Array:
    if period_steps <= 0:
        raise ValueError("period_steps must be positive")
    return jnp.mod(step - phase_steps, period_steps) == 0


def sample_and_hold[T](held: T, sampled: T, update: jax.Array) -> T:
    def select(old: jax.Array, new: jax.Array) -> jax.Array:
        return jnp.where(update, new, old)

    return jax.tree.map(select, held, sampled)
