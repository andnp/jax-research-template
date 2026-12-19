"""A sensor that reports its measured value a dead time late, in sampling periods.

A pure dead time e^(-θs) sampled every T becomes the shift z^(-k) with k = θ / T, so the reading at a
boundary is the true value k samples earlier. A fractional k interpolates linearly between the neighbouring
samples, so the delay can be stepped and fitted continuously. Before k samples exist the initial value is repeated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation

if TYPE_CHECKING:
    from process_control.authoring import Fitted


@jax_dataclass
class DeadTimeParams:
    """Dead time in hours, limited to the sensor's history."""

    delay_h: jax.Array | float | Fitted


@jax_dataclass
class DeadTimeState:
    """Sampled values, newest first, and the reported reading."""

    history: jax.Array
    reading: jax.Array


@dataclass(frozen=True)
class DeadTimeSensor:
    """Report the value sampled delay_h / dt samples earlier, keeping `max_samples` past samples."""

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
        if not isinstance(params.delay_h, (jax.Array, float)):
            raise TypeError("a Fitted dead time must be resolved by Plant.bind before sampling")
        history = jnp.concatenate((jnp.asarray(value, dtype=state.history.dtype)[None], state.history[:-1]))
        samples = jnp.clip(params.delay_h / dt, 0.0, self.max_samples)
        whole = jnp.floor(samples).astype(jnp.int32)
        fraction = (samples - whole).astype(history.dtype)
        reading = (1.0 - fraction) * history[whole] + fraction * history[jnp.minimum(whole + 1, self.max_samples)]
        return DeadTimeState(history, reading), reading


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("Seborg, D. E.", "Edgar, T. F.", "Mellichamp, D. A.", "Doyle, F. J."),
        year=2016,
        title="Process Dynamics and Control",
        venue="Wiley, 4th edition; time-delay transfer function and its sampled z-domain shift",
        note="Section not verified; confirm before release.",
    ),
    Citation(
        authors=("Laakso, T. I.", "Valimaki, V.", "Karjalainen, M.", "Laine, U. K."),
        year=1996,
        title="Splitting the unit delay: tools for fractional delay filter design",
        venue="IEEE Signal Processing Magazine 13(1), 30-60; first-order Lagrange (linear) interpolation",
        doi="10.1109/79.482137",
    ),
)
