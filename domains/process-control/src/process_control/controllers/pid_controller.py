"""PID controller composed from PI feedback and measurement derivative action."""

from dataclasses import dataclass

import jax

from process_control._jax_dataclass import jax_dataclass
from process_control.controllers.derivative import DerivativeParams, DerivativeState
from process_control.controllers.derivative import reset as derivative_reset
from process_control.controllers.derivative import step as derivative_step
from process_control.controllers.pi_controller import PIControllerOutput, PIControllerParams, PIControllerState
from process_control.controllers.pi_controller import reset as pi_reset
from process_control.controllers.pi_controller import step_with_diagnostics as pi_step_with_diagnostics


@dataclass(frozen=True)
class PIDControllerParams:
    kp: float | jax.Array
    ki: float | jax.Array
    kd: float | jax.Array
    ff: float | jax.Array
    output_min: float | jax.Array
    output_max: float | jax.Array
    max_integral: float | jax.Array


@jax_dataclass
class PIDControllerState:
    pi: PIControllerState
    derivative: DerivativeState

    @staticmethod
    def create() -> "PIDControllerState":
        return PIDControllerState(
            pi=PIControllerState.create(),
            derivative=DerivativeState.create(),
        )


def reset(rng_key: jax.Array) -> PIDControllerState:
    return PIDControllerState(pi=pi_reset(rng_key), derivative=derivative_reset(rng_key))


def step_with_diagnostics(
    state: PIDControllerState,
    measurement: jax.Array,
    setpoint: jax.Array,
    params: PIDControllerParams,
    dt: jax.Array,
) -> tuple[PIDControllerState, PIControllerOutput]:
    derivative_state, derivative = derivative_step(
        state.derivative,
        measurement,
        DerivativeParams(kd=params.kd),
        dt,
    )
    pi_state, output = pi_step_with_diagnostics(
        state.pi,
        measurement,
        setpoint,
        PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.ff + derivative,
            output_min=params.output_min,
            output_max=params.output_max,
            max_integral=params.max_integral,
        ),
        dt,
    )
    return PIDControllerState(pi=pi_state, derivative=derivative_state), output
