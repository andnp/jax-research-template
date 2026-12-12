from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import jax

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.ramp_limited import RampLimitedActuatorParams, RampLimitedActuatorState
from process_control.actuators.ramp_limited import step as ramp_limited_step
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState
from process_control.controllers.pi_controller import reset as pi_reset
from process_control.controllers.pi_controller import step as pi_step
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step


class SensorInstrument[S, P](Protocol):
    def reset(self, initial: jax.Array, key: jax.Array, params: P) -> S: ...

    def reading(self, state: S) -> jax.Array: ...

    def sample(self, state: S, value: jax.Array, params: P, dt: jax.Array): ...


class ActuatorInstrument[S, P](Protocol):
    def reset(self, initial: jax.Array, params: P) -> S: ...

    def apply(self, state: S, command: jax.Array, params: P, dt: jax.Array): ...


class ControllerInstrument[S, P](Protocol):
    def reset(self, key: jax.Array, params: P) -> S: ...

    def update(self, state: S, measurement: jax.Array, setpoint: jax.Array, params: P, dt: jax.Array): ...


@dataclass(frozen=True)
class SensorBinding[S, P]:
    adapter: SensorInstrument[S, P]
    source: str
    params_name: str


@dataclass(frozen=True)
class ActuatorBinding[S, P]:
    adapter: ActuatorInstrument[S, P]
    signal: str
    params_name: str


@dataclass(frozen=True)
class LoopBinding[S, P]:
    adapter: ControllerInstrument[S, P]
    sensor: str
    actuator: str
    setpoint_action: str | None
    params_name: str


@dataclass(frozen=True)
class Instrumentation[SS, SP, AS, AP, CS, CP]:
    sensors: Mapping[str, SensorBinding[SS, SP]]
    actuators: Mapping[str, ActuatorBinding[AS, AP]]
    loops: Mapping[str, LoopBinding[CS, CP]]


@jax_dataclass
class LevelSensorParams:
    t90: jax.Array
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array
    noise_period: jax.Array


@dataclass(frozen=True)
class LevelSensor:
    def reset(self, initial: jax.Array, key: jax.Array, params: LevelSensorParams):
        return sensor_reset(initial, self._sensor_params(params), key)

    def sample(self, state: SensorState, value: jax.Array, params: LevelSensorParams, dt: jax.Array):
        return sensor_step(state, value, self._sensor_params(params), dt)

    def reading(self, state: SensorState) -> jax.Array:
        return state.reading

    def _sensor_params(self, params: LevelSensorParams):
        return SensorParams(
            SensorClass(t90=params.t90, order=1),
            low=params.low,
            high=params.high,
            noise_std=params.noise_std,
            noise_period=params.noise_period,
        )


@jax_dataclass
class RampPumpParams:
    minimum: jax.Array
    maximum: jax.Array
    ramp_rate: jax.Array


@dataclass(frozen=True)
class RampLimitedPump:
    def reset(self, initial: jax.Array, params: RampPumpParams):
        del params
        return RampLimitedActuatorState(current_output=initial)

    def apply(self, state: RampLimitedActuatorState, command: jax.Array, params: RampPumpParams, dt: jax.Array):
        actuator_params = RampLimitedActuatorParams(
            max_output=params.maximum,
            min_output=params.minimum,
            max_ramp_rate=params.ramp_rate,
        )
        return ramp_limited_step(state, command, actuator_params, dt)


@jax_dataclass
class PILevelLoopParams:
    kp: jax.Array
    ki: jax.Array
    ff: jax.Array
    low: jax.Array
    high: jax.Array
    mode: jax.Array
    local_setpoint: jax.Array


@dataclass(frozen=True)
class PILevelLoop:
    modes: LoopModeCodes

    def reset(self, key: jax.Array, params: PILevelLoopParams):
        del params
        return pi_reset(key)

    def update(
        self,
        state: PIControllerState,
        measurement: jax.Array,
        setpoint: jax.Array,
        params: PILevelLoopParams,
        dt: jax.Array,
    ):
        selected = self.modes.setpoint(params.mode, setpoint, params.local_setpoint)
        controller_params = PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.ff,
            output_min=params.low,
            output_max=params.high,
        )
        return pi_step(state, measurement, selected, controller_params, dt, hold=self.modes.is_manual(params.mode))
