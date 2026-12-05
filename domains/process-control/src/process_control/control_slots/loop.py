"""Controller-backed drives for declared process handles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol

import jax

from process_control.control_slots.sources import Open, Setpoint, collect_open_sources
from process_control.controllers import pi_controller
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState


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
        low: float,
        high: float,
        dt: jax.Array,
        hold: jax.Array | bool = False,
    ) -> tuple[object, LoopResult]: ...


@dataclass(frozen=True)
class PIControllerAdapter:
    params: PIControllerParams

    def reset(self, key: jax.Array) -> PIControllerState:
        return pi_controller.reset(key)

    def step_with_diagnostics(
        self,
        state: object,
        measurement: jax.Array,
        setpoint: jax.Array,
        residual: jax.Array,
        low: float,
        high: float,
        dt: jax.Array,
        hold: jax.Array | bool = False,
    ) -> tuple[PIControllerState, LoopResult]:
        if not isinstance(state, PIControllerState):
            raise TypeError("PI loop state must be a PIControllerState")
        params = replace(self.params, ff=self.params.ff + residual, output_min=low, output_max=high)
        next_state, result = pi_controller.step_with_diagnostics(state, measurement, setpoint, params, dt, hold)
        return next_state, LoopResult(raw=result.raw - residual, applied=result.saturated, saturated=result.is_saturated)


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
