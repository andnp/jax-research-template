"""PID loop adapter for the bound instrumentation model."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.controllers.derivative import DerivativeParams, DerivativeState
from process_control.controllers.derivative import reset as derivative_reset
from process_control.controllers.derivative import step as derivative_step
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState
from process_control.controllers.pi_controller import reset as pi_reset
from process_control.controllers.pi_controller import step as pi_step


@jax_dataclass
class PIDLoopParams:
    kp: jax.Array
    ki: jax.Array
    kd: jax.Array
    feedforward: jax.Array
    output_low: jax.Array
    output_high: jax.Array
    mode: jax.Array
    local_setpoint: jax.Array


@jax_dataclass
class PIDLoopState:
    pi: PIControllerState
    derivative: DerivativeState
    output: jax.Array


@dataclass(frozen=True)
class PIDLoopInstrument:
    modes: LoopModeCodes = LoopModeCodes(remote=1, local=0, manual=(2,))

    def reset(self, key: jax.Array, params: PIDLoopParams) -> PIDLoopState:
        return PIDLoopState(pi=pi_reset(key), derivative=derivative_reset(key), output=params.feedforward)

    def update(
        self,
        state: PIDLoopState,
        measurement: jax.Array,
        setpoint: jax.Array,
        params: PIDLoopParams,
        dt: jax.Array,
    ) -> tuple[PIDLoopState, jax.Array]:
        selected_setpoint = self.modes.setpoint(params.mode, setpoint, params.local_setpoint)
        derivative_state, derivative = derivative_step(
            state.derivative, measurement, DerivativeParams(params.kd), dt
        )
        manual = self.modes.is_manual(params.mode)
        derivative_state = DerivativeState(
            previous_measurement=jnp.where(manual, state.derivative.previous_measurement, derivative_state.previous_measurement),
            initialized=jnp.where(manual, state.derivative.initialized, derivative_state.initialized),
        )
        pi_params = PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.feedforward + derivative,
            output_min=params.output_low,
            output_max=params.output_high,
        )
        pi_state, output = pi_step(state.pi, measurement, selected_setpoint, pi_params, dt, hold=manual)
        output = jnp.where(manual, state.output, output)
        return PIDLoopState(pi_state, derivative_state, output), output
