"""Controller-backed drives for declared process handles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp

from process_control.control_slots.sources import Open, Setpoint, collect_open_sources
from process_control.controllers import pi_controller, pid_controller
from process_control.controllers.derivative import DerivativeState
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, track_output
from process_control.controllers.pid_controller import PIDControllerParams, PIDControllerState


class LoopResult(NamedTuple):
    raw: jax.Array
    applied: jax.Array
    saturated: jax.Array


class LoopController(Protocol):
    def reset(self, key: jax.Array) -> object: ...

    def step_with_diagnostics(
        self,
        state: object,
        measurement: jax.Array,
        setpoint: jax.Array,
        residual: jax.Array,
        low: float | jax.Array,
        high: float | jax.Array,
        dt: jax.Array,
        hold: jax.Array | bool = False,
    ) -> tuple[object, LoopResult]: ...


@dataclass(frozen=True)
class PIControllerAdapter:
    params: PIControllerParams
    initial_output: float | jax.Array | None = None

    def reset(self, key: jax.Array) -> PIControllerState:
        state = pi_controller.reset(key)
        if self.initial_output is None:
            return state
        return self.tracked_state(jnp.array(0.0), jnp.array(0.0), jnp.asarray(self.initial_output))

    def tracked_state(self, measurement: jax.Array, setpoint: jax.Array, output: jax.Array) -> PIControllerState:
        return track_output(PIControllerState(integral=jnp.zeros(())), measurement, setpoint, output, self.params)

    def step_with_diagnostics(
        self,
        state: object,
        measurement: jax.Array,
        setpoint: jax.Array,
        residual: jax.Array,
        low: float | jax.Array,
        high: float | jax.Array,
        dt: jax.Array,
        hold: jax.Array | bool = False,
    ) -> tuple[PIControllerState, LoopResult]:
        if not isinstance(state, PIControllerState):
            raise TypeError("PI loop state must be a PIControllerState")
        params = replace(self.params, ff=self.params.ff + residual, output_min=low, output_max=high)
        next_state, result = pi_controller.step_with_diagnostics(state, measurement, setpoint, params, dt, hold)
        return next_state, LoopResult(raw=result.raw - residual, applied=result.saturated, saturated=result.is_saturated)


@dataclass(frozen=True)
class PIDControllerAdapter:
    params: PIDControllerParams
    initial_output: float | jax.Array | None = None

    def reset(self, key: jax.Array) -> PIDControllerState:
        state = pid_controller.reset(key)
        if self.initial_output is None:
            return state
        params = PIControllerParams(
            kp=self.params.kp,
            ki=self.params.ki,
            ff=self.params.ff,
            output_min=self.params.output_min,
            output_max=self.params.output_max,
            max_integral=self.params.max_integral,
        )
        pi_state = track_output(state.pi, jnp.array(0.0), jnp.array(0.0), jnp.asarray(self.initial_output), params)
        return PIDControllerState(pi=pi_state, derivative=state.derivative)

    def step_with_diagnostics(
        self,
        state: object,
        measurement: jax.Array,
        setpoint: jax.Array,
        residual: jax.Array,
        low: float | jax.Array,
        high: float | jax.Array,
        dt: jax.Array,
        hold: jax.Array | bool = False,
    ) -> tuple[PIDControllerState, LoopResult]:
        if not isinstance(state, PIDControllerState):
            raise TypeError("PID loop state must be a PIDControllerState")
        params = replace(self.params, ff=self.params.ff + residual, output_min=low, output_max=high)
        next_state, result = pid_controller.step_with_diagnostics(state, measurement, setpoint, params, dt)
        held_state = PIDControllerState(
            pi=PIControllerState(integral=jnp.where(hold, state.pi.integral, next_state.pi.integral)),
            derivative=DerivativeState(
                previous_measurement=jnp.where(
                    hold,
                    state.derivative.previous_measurement,
                    next_state.derivative.previous_measurement,
                ),
                initialized=jnp.where(hold, state.derivative.initialized, next_state.derivative.initialized),
            ),
        )
        return held_state, LoopResult(raw=result.raw - residual, applied=result.saturated, saturated=result.is_saturated)


@dataclass(frozen=True)
class Loop:
    controller: LoopController
    measurement: str
    setpoint: Setpoint
    modes: LoopModeCodes
    residual: Open | None = None

    def open_sources(self) -> tuple[Open, ...]:
        sources = collect_open_sources((self.setpoint,))
        return sources if self.residual is None else (*sources, self.residual)

    @property
    def mode(self) -> int:
        return self.modes.remote if collect_open_sources((self.setpoint,)) else self.modes.local
