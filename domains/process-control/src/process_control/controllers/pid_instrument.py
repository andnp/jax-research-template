"""PID loop adapter for the bound instrumentation model."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.controllers.derivative import DerivativeParams, DerivativeState
from process_control.controllers.derivative import reset as derivative_reset
from process_control.controllers.derivative import step as derivative_step
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, track_output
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
    setpoint_weight: float | jax.Array = 1.0
    manual_output: jax.Array | None = None


@jax_dataclass
class PIDLoopState:
    pi: PIControllerState
    derivative: DerivativeState
    output: jax.Array


@dataclass(frozen=True)
class PIDLoopInstrument:
    """A PID loop with remote, local, and manual modes.

    The proportional term acts on `setpoint_weight` times the setpoint. In manual the loop holds its last output,
    or, given a `manual_output`, drives that output and tracks its integral for a bumpless return to automatic.
    """

    modes: LoopModeCodes = LoopModeCodes(remote=1, local=0, manual=(2,))

    def parameter_units(self, output_unit: str, setpoint_unit: str) -> Mapping[str, str]:
        return {
            "mode": "dimensionless",
            "local_setpoint": setpoint_unit,
            "setpoint_weight": "dimensionless",
            "manual_output": output_unit,
        }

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
            setpoint_weight=params.setpoint_weight,
        )
        pi_state, output = pi_step(state.pi, measurement, selected_setpoint, pi_params, dt, hold=manual)
        if params.manual_output is None:
            output = jnp.where(manual, state.output, output)
        else:
            tracked = track_output(state.pi, measurement, selected_setpoint, params.manual_output, pi_params)
            pi_state = PIControllerState(integral=jnp.where(manual, tracked.integral, pi_state.integral))
            output = jnp.where(manual, jnp.clip(params.manual_output, params.output_low, params.output_high), output)
        return PIDLoopState(pi_state, derivative_state, output), output
