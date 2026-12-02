"""A PI outer loop whose bounded output is the setpoint of an inner loop."""

from dataclasses import dataclass

import jax

from process_control.controllers import pi_controller
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState


@dataclass(frozen=True)
class CascadeParams:
    outer: PIControllerParams


def reset() -> PIControllerState:
    return PIControllerState.create()


def step(
    state: PIControllerState,
    measurement: jax.Array,
    setpoint: jax.Array,
    params: CascadeParams,
    dt: jax.Array,
) -> tuple[PIControllerState, jax.Array]:
    next_state, result = pi_controller.step_with_diagnostics(state, measurement, setpoint, params.outer, dt)
    return next_state, result.saturated
