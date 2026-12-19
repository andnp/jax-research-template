"""A sensor that reports its measured value a whole number of sampling periods late.

A pure dead time e^(-θs) sampled every T becomes the shift z^(-k) with k = θ / T, so the reading at a
boundary is the true value k samples earlier. Before k samples exist the initial value is repeated.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation


@jax_dataclass
class DeadTimeParams:
    """Dead time in hours; rounded to whole sampling periods and limited to the sensor's history."""

    delay_h: jax.Array | float


@jax_dataclass
class DeadTimeState:
    """Sampled values, newest first, and the reported reading."""

    history: jax.Array
    reading: jax.Array


@dataclass(frozen=True)
class DeadTimeSensor:
    """Report the value sampled round(delay_h / dt) samples earlier, keeping `max_samples` past samples."""

    max_samples: int

    def __post_init__(self) -> None:
        if self.max_samples < 0:
            raise ValueError("dead-time sensor history must be non-negative")

    def reset(self, initial: jax.Array, key: jax.Array, params: DeadTimeParams) -> DeadTimeState:
        del key, params
        value = jnp.asarray(initial)
        return DeadTimeState(jnp.broadcast_to(value, (self.max_samples + 1, *value.shape)), value)

    def reading(self, state: DeadTimeState) -> jax.Array:
        return state.reading

    def sample(
        self, state: DeadTimeState, value: jax.Array, params: DeadTimeParams, dt: float | jax.Array, key: jax.Array
    ) -> tuple[DeadTimeState, jax.Array]:
        del key
        history = jnp.concatenate((jnp.asarray(value, dtype=state.history.dtype)[None], state.history[:-1]))
        samples = jnp.clip(jnp.round(params.delay_h / dt), 0, self.max_samples).astype(jnp.int32)
        reading = history[samples]
        return DeadTimeState(history, reading), reading


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("Seborg, D. E.", "Edgar, T. F.", "Mellichamp, D. A.", "Doyle, F. J."),
        year=2016,
        title="Process Dynamics and Control",
        venue="Wiley, 4th edition; time-delay transfer function and its sampled z-domain shift",
        note="Section not verified; confirm before release.",
    ),
)
