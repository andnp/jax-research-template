"""Metering pump with a stable-range floor (turndown) and a transport delay along the dose line.

Rates and times share one unit system (for example mol/min and min). `dt` is a parameter rather than a
`step` argument because it fixes the length of the delay history and the interpolation weights, which
must be static; a per-call `dt` could silently disagree with the state it is applied to.
"""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass


@dataclass(frozen=True)
class MeteringPumpParams:
    """Stable range [max_output / turndown, max_output]; commands below half the floor stop the pump.

    The rate delivered to the process is the pump output delayed by `delay` along the dose line, with
    `delay` and `dt` in the same time unit.
    """

    max_output: jax.Array | float
    turndown: jax.Array | float
    delay: jax.Array | float
    dt: float

    def __post_init__(self) -> None:
        if isinstance(self.turndown, (int, float)) and isinstance(self.delay, (int, float)):
            if self.turndown < 1 or self.delay < 0 or self.dt <= 0:
                raise ValueError("turndown must be at least 1, delay non-negative and dt positive")

    @property
    def min_output(self) -> jax.Array | float:
        return self.max_output / self.turndown

    @property
    def lag_steps(self) -> int:
        return math.floor(float(self.delay) / self.dt)


@jax_dataclass
class MeteringPumpState:
    history: jax.Array  # pump output of the most recent lag_steps + 1 steps, newest first


def reset(
    params: MeteringPumpParams,
    output: float | jax.Array = 0.0,
    history_steps: int | None = None,
) -> MeteringPumpState:
    """A pump that has been running at `output` for longer than its line delay."""
    length = params.lag_steps + 1 if history_steps is None else history_steps
    return MeteringPumpState(history=jnp.full(length, jnp.asarray(output, dtype=float)))


def step(state: MeteringPumpState, command: jax.Array, params: MeteringPumpParams) -> tuple[MeteringPumpState, jax.Array, jax.Array]:
    """Advance one step, returning the pump output and the rate delivered to the process, averaged over the step.

    For a piecewise-constant output the delayed signal averaged over a step is exact:
    frac * u[k-m-1] + (1 - frac) * u[k-m] with delay = (m + frac) * dt.
    """
    floor = params.min_output
    output = jnp.where(command < 0.5 * floor, 0.0, jnp.clip(command, floor, params.max_output))
    delayed_steps = params.delay / params.dt
    whole_steps = jnp.floor(delayed_steps).astype(jnp.int32)
    fraction = delayed_steps - whole_steps
    history = jnp.concatenate([output[None], state.history])
    current = history[whole_steps]
    preceding = history[jnp.minimum(whole_steps + 1, history.shape[0] - 1)]
    delivered = fraction * preceding + (1.0 - fraction) * current
    return MeteringPumpState(history=history[: state.history.shape[0]]), output, delivered
