"""Pure scheduling primitives for sampled process signals."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Schedule:
    """A time- and context-dependent scalar, traced inside JIT."""

    function: Callable[[jax.Array, Mapping[str, jax.Array]], float | jax.Array]


def periodic_event(step: jax.Array, period_steps: int, phase_steps: int = 0) -> jax.Array:
    if period_steps <= 0:
        raise ValueError("period_steps must be positive")
    return jnp.mod(step - phase_steps, period_steps) == 0


def sample_and_hold[T](held: T, sampled: T, update: jax.Array) -> T:
    def select(old: jax.Array, new: jax.Array) -> jax.Array:
        return jnp.where(update, new, old)

    return jax.tree.map(select, held, sampled)


def held_sample[T](trajectory: T, step: jax.Array) -> T:
    """The step's sample of every leaf's leading time axis, holding each leaf's final sample after it runs out."""

    def sample(leaf: jax.Array) -> jax.Array:
        return leaf[jnp.minimum(step, leaf.shape[0] - 1)]

    return jax.tree.map(sample, trajectory)
