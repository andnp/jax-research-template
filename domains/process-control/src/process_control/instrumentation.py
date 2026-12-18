from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.ramp_limited import RampLimitedActuatorState
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, track_output
from process_control.controllers.pi_controller import reset as pi_reset
from process_control.controllers.pi_controller import step as pi_step
from process_control.events import CrossingDirection, EventSpec, EventTolerance
from process_control.fields import LocalField
from process_control.flowsheet import ContinuousInput, FlowsheetReport, Port, RhsEvaluation
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import CheckResult, IntegrationContext, check_result
from process_control.sensors import flow_sensor
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step
from process_control.streams import Stream
from process_control.unit_registry import validate_unit


class SensorInstrument[S, P](Protocol):
    def reset(self, initial: jax.Array, key: jax.Array, params: P) -> S: ...

    def reading(self, state: S) -> jax.Array: ...

    def sample(self, state: S, value: jax.Array, params: P, dt: float | jax.Array, key: jax.Array) -> tuple[S, jax.Array]: ...


class ActuatorInstrument[S, P](Protocol):
    def reset(self, params: P) -> S: ...

    def apply(self, state: S, command: jax.Array, params: P, dt: jax.Array) -> tuple[S, jax.Array]: ...

    def commit(self, state: S, realized: jax.Array, params: P) -> S: ...

    def output(self, state: S) -> jax.Array: ...


type ContinuousInputFactory[S, P] = Callable[[str, str, S, jax.Array, P], ContinuousInput[S, P]]


class ControllerInstrument[S, P](Protocol):
    def reset(self, key: jax.Array, params: P) -> S: ...

    def update(self, state: S, measurement: jax.Array, setpoint: jax.Array, params: P, dt: jax.Array) -> tuple[S, jax.Array]: ...


@jax_dataclass
class FlowMeterParams:
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array
    bias: jax.Array
    dropout_probability: jax.Array


@dataclass(frozen=True)
class FlowMeterInstrument:
    def reset(self, initial: jax.Array, key: jax.Array, params: FlowMeterParams) -> flow_sensor.FlowSensorState:
        del key
        return flow_sensor.FlowSensorState(held_value=jax.numpy.clip(initial, params.low, params.high))

    def reading(self, state: flow_sensor.FlowSensorState) -> jax.Array:
        return state.held_value

    def sample(
        self,
        state: flow_sensor.FlowSensorState,
        value: jax.Array,
        params: FlowMeterParams,
        dt: float | jax.Array,
        key: jax.Array,
    ) -> tuple[flow_sensor.FlowSensorState, jax.Array]:
        del dt
        primitive_params = flow_sensor.FlowSensorParams(params.noise_std, params.bias, params.dropout_probability)
        next_state, reading = flow_sensor.step(state, value, primitive_params, key)
        reading = jax.numpy.clip(reading, params.low, params.high)
        return flow_sensor.FlowSensorState(held_value=reading), reading


@jax_dataclass
class ResponseAnalyzerParams:
    t90: jax.Array
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array
    drift_std_per_sqrt_h: jax.Array


@dataclass(frozen=True)
class ResponseAnalyzerInstrument:
    order: int = 1
    noise_period_h: float = 1.0 / 60.0
    sample_interval_h: float = 0.0

    def _sensor_params(self, params: ResponseAnalyzerParams) -> SensorParams:
        return SensorParams(
            SensorClass(t90=params.t90, order=self.order, sample_interval=self.sample_interval_h),
            params.low,
            params.high,
            params.noise_std,
            noise_period=self.noise_period_h,
            drift_std_per_sqrt_h=params.drift_std_per_sqrt_h,
        )

    def reset(self, initial: jax.Array, key: jax.Array, params: ResponseAnalyzerParams) -> SensorState:
        return sensor_reset(jax.numpy.clip(initial, params.low, params.high), self._sensor_params(params), key)

    def reading(self, state: SensorState) -> jax.Array:
        return state.reading

    def sample(
        self,
        state: SensorState,
        value: jax.Array,
        params: ResponseAnalyzerParams,
        dt: float | jax.Array,
        key: jax.Array,
    ) -> tuple[SensorState, jax.Array]:
        return sensor_step(state, value, self._sensor_params(params), dt, key)


@dataclass(frozen=True)
class PassthroughInstrument:
    def reset(self, initial: jax.Array, key: jax.Array, params: None) -> jax.Array:
        del key, params
        return initial

    def reading(self, state: jax.Array) -> jax.Array:
        return state

    def sample(
        self, state: jax.Array, value: jax.Array, params: None, dt: float | jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del state, params, dt, key
        return value, value


@dataclass(frozen=True)
class PassthroughActuator:
    def reset(self, params: jax.Array) -> jax.Array:
        return params

    def apply(
        self, state: jax.Array, command: jax.Array, params: jax.Array, dt: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        del state, params, dt
        return command, command

    def commit(self, state: jax.Array, realized: jax.Array, params: jax.Array) -> jax.Array:
        del state, params
        return realized

    def output(self, state: jax.Array) -> jax.Array:
        return state


def inlet_flow_read(
    name: str = "influent",
) -> Callable[[Mapping[str, object], Mapping[str, object], Mapping[str, jax.Array], FlowsheetReport], jax.Array]:
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inputs, report
        stream = inlets[name]
        if not isinstance(stream, Stream):
            raise TypeError(f"inlet {name!r} must be a stream")
        return stream.flow

    return read


def draw_shortfall_read(
    node: str, draw: str, signal: str | None = None
) -> Callable[[Mapping[str, object], RhsEvaluation, Mapping[str, jax.Array], IntegrationContext], Mapping[str, jax.Array]]:
    """Read the unmet commanded flow for one draw as a ledger rate named `shortfall`."""
    command_signal = f"q_{draw}" if signal is None else signal

    def rates(
        state: Mapping[str, object],
        evaluation: RhsEvaluation,
        inputs: Mapping[str, jax.Array],
        context: IntegrationContext,
    ) -> Mapping[str, jax.Array]:
        del state, context
        delivered = evaluation.streams[Port(node, draw)].flow
        return {"shortfall": jnp.maximum(inputs[command_signal] - delivered, 0.0)}

    return rates


def input_signal_read(
    signal: str, scale: float = 1.0
) -> Callable[[Mapping[str, object], Mapping[str, object], Mapping[str, jax.Array], FlowsheetReport], jax.Array]:
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[signal] * scale

    return read


@dataclass(frozen=True)
class IntervalIntegral:
    """Expose one accepted flowsheet ledger quadrature as an interval sensor."""

    ledger: str
    rate: str


@dataclass(frozen=True)
class SensorBinding[S, P]:
    """Read a plant value or actuator output exposed through `actuator_output_signal`."""

    adapter: SensorInstrument[S, P]
    source: str
    params_name: str
    shape: tuple[int, ...]
    unit: str
    read: Callable[[Mapping[str, object], Mapping[str, object], Mapping[str, jax.Array], FlowsheetReport], jax.Array] | IntervalIntegral

    def __post_init__(self) -> None:
        validate_unit(self.unit)


def actuator_output_signal(name: str) -> str:
    return f"actuator.{name}.output"


@dataclass(frozen=True)
class ActuatorBinding[S, P]:
    adapter: ActuatorInstrument[S, P]
    signal: str
    params_name: str
    shape: tuple[int, ...]
    command_unit: str
    feedback: Callable[[object], jax.Array] | None = None
    active_signal: str | None = None
    continuous: ContinuousInputFactory[S, P] | None = None

    def __post_init__(self) -> None:
        validate_unit(self.command_unit)


@dataclass(frozen=True)
class LoopBinding[S, P]:
    adapter: ControllerInstrument[S, P]
    sensor: str
    actuator: str
    setpoint_action: str | None
    params_name: str
    setpoint_shape: tuple[int, ...]
    setpoint_unit: str
    param_signals: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_unit(self.setpoint_unit)


@dataclass(frozen=True)
class InputSignalSpec:
    shape: tuple[int, ...]
    unit: str | tuple[str, ...]

    def __post_init__(self) -> None:
        validate_unit(self.unit)
        if isinstance(self.unit, tuple) and (not self.shape or len(self.unit) != self.shape[-1]):
            raise ValueError("unit labels must match the final signal dimension")


@dataclass(frozen=True)
class Instrumentation[SensorBindingT, AS, AP, CS, CP]:
    sensors: Mapping[str, SensorBindingT]
    actuators: Mapping[str, ActuatorBinding[AS, AP]]
    loops: Mapping[str, LoopBinding[CS, CP]]
    signals: Mapping[str, InputSignalSpec]
    default_params: Mapping[str, object]


@jax_dataclass
class LevelSensorParams:
    t90: jax.Array
    low: jax.Array
    high: jax.Array
    noise_std: jax.Array


@dataclass(frozen=True)
class LevelSensor:
    noise_period: float = 1.0 / 60.0

    def reset(self, initial: jax.Array, key: jax.Array, params: LevelSensorParams) -> SensorState:
        bounded = jax.numpy.clip(initial, params.low, params.high)
        return sensor_reset(bounded, self._sensor_params(params), key)

    def sample(
        self, state: SensorState, value: jax.Array, params: LevelSensorParams, dt: float | jax.Array, key: jax.Array
    ) -> tuple[SensorState, jax.Array]:
        return sensor_step(state, value, self._sensor_params(params), dt, key)

    def reading(self, state: SensorState) -> jax.Array:
        return state.reading

    def _sensor_params(self, params: LevelSensorParams) -> SensorParams:
        return SensorParams(
            SensorClass(t90=params.t90, order=1),
            low=params.low,
            high=params.high,
            noise_std=params.noise_std,
            noise_period=self.noise_period,
        )


@jax_dataclass
class RampPumpParams:
    minimum: jax.Array
    maximum: jax.Array
    ramp_rate: jax.Array
    initial_output: jax.Array = field(default_factory=lambda: jax.numpy.asarray(0.0))
    stop_output: jax.Array = field(default_factory=lambda: jax.numpy.asarray(0.0))
    active: jax.Array = field(default_factory=lambda: jax.numpy.asarray(True))


@dataclass(frozen=True)
class RampLimitedPump:
    def reset(self, params: RampPumpParams) -> RampLimitedActuatorState:
        output = jnp.where(params.active & (params.initial_output >= params.stop_output), params.initial_output, 0.0)
        return RampLimitedActuatorState(current_output=output)

    def apply(
        self, state: RampLimitedActuatorState, command: jax.Array, params: RampPumpParams, dt: jax.Array
    ) -> tuple[RampLimitedActuatorState, jax.Array]:
        del state, command, params, dt
        raise RuntimeError("RampLimitedPump must be bound through continuous_input")

    def commit(
        self, state: RampLimitedActuatorState, realized: jax.Array, params: RampPumpParams
    ) -> RampLimitedActuatorState:
        del state, params
        return RampLimitedActuatorState(current_output=realized)

    def output(self, state: RampLimitedActuatorState) -> jax.Array:
        return state.current_output

    def continuous_input(
        self,
        state_name: str,
        signal: str,
        state: RampLimitedActuatorState,
        command: jax.Array,
        params: RampPumpParams,
    ) -> ContinuousInput[RampLimitedActuatorState, RampPumpParams]:
        """Prepare a pump's boundary jump and expose its ramp as integrated state."""
        stopped_below_minimum = (params.minimum > 0.0) & (command <= params.stop_output)
        starting = (state.current_output <= params.stop_output) & (command > params.stop_output)
        target = jnp.clip(command, params.minimum, params.maximum)
        instantaneous = jnp.isposinf(params.ramp_rate)
        start_output = jnp.where(
            starting,
            jnp.maximum(state.current_output, jnp.maximum(params.minimum, params.stop_output)),
            state.current_output,
        )
        realized = jnp.where(instantaneous, target, start_output)
        stopped = ~params.active | stopped_below_minimum | (realized < params.stop_output)
        output = jnp.where(stopped, 0.0, realized)
        modes = {
            "ramping_up": ~stopped & ~instantaneous & (target > output),
            "ramping_down": ~stopped & ~instantaneous & (target < output),
        }

        def no_checks(
            current: RampLimitedActuatorState,
            _: Mapping[str, jax.Array],
            __: RampPumpParams,
            ___: Mapping[str, jax.Array],
        ) -> CheckResult:
            del current
            return check_result(())

        def surface(
            current: RampLimitedActuatorState,
            actuator_params: RampPumpParams,
            __: Mapping[str, jax.Array],
            values: Mapping[str, jax.Array],
            ___: Mapping[LocalField, jax.Array],
        ) -> jax.Array:
            target = jnp.clip(values["command"], actuator_params.minimum, actuator_params.maximum)
            return current.current_output - target

        def event_spec(
            direction: str,
            mode: str,
            crossing: CrossingDirection,
            params_unit: str,
        ) -> EventSpec[RampLimitedActuatorState, RampPumpParams]:
            def active_mode(current_modes: Mapping[str, jax.Array]) -> jax.Array:
                return current_modes[mode]

            def stop_ramping(current_modes: Mapping[str, jax.Array]) -> Mapping[str, jax.Array]:
                del current_modes
                return {mode: jnp.asarray(False)}

            def time_to_crossing(
                current: RampLimitedActuatorState,
                actuator_params: RampPumpParams,
                _: Mapping[str, jax.Array],
                values: Mapping[str, jax.Array],
                ___: Mapping[LocalField, jax.Array],
            ) -> jax.Array:
                target = jnp.clip(values["command"], actuator_params.minimum, actuator_params.maximum)
                distance = target - current.current_output if direction == "up" else current.current_output - target
                rate = jnp.maximum(actuator_params.ramp_rate, 0.0)
                safe_rate = jnp.where(rate > 0.0, rate, 1.0)
                return jnp.where(rate > 0.0, jnp.maximum(distance, 0.0) / safe_rate, jnp.inf)

            return EventSpec[RampLimitedActuatorState, RampPumpParams](
                f"target_{direction}",
                surface,
                params_unit,
                crossing,
                active_mode,
                EventTolerance(1e-10, 1e-10),
                stop_ramping,
                (mode,),
                time_to_crossing=time_to_crossing,
            )

        event_specs = tuple(
            event_spec(direction, mode, crossing, params_unit)
            for direction, mode, crossing, params_unit in (
                ("up", "ramping_up", CrossingDirection.UP, "actuator output"),
                ("down", "ramping_down", CrossingDirection.DOWN, "actuator output"),
            )
        )
        policy = IntegrationPolicy(
            check_names=(),
            check_domain_state=no_checks,
            modes={name: name for name in modes},
            finite_state=True,
            events=event_specs,
        )

        def derivative(
            current: RampLimitedActuatorState,
            _: jax.Array,
            actuator_params: RampPumpParams,
            current_modes: Mapping[str, jax.Array],
        ) -> RampLimitedActuatorState:
            rate = jnp.where(jnp.isposinf(actuator_params.ramp_rate), 0.0, jnp.maximum(actuator_params.ramp_rate, 0.0))
            return RampLimitedActuatorState(
                jnp.where(current_modes["ramping_up"], rate, jnp.where(current_modes["ramping_down"], -rate, 0.0))
            )

        return ContinuousInput(
            state_name=state_name,
            signal=signal,
            state=RampLimitedActuatorState(output),
            command=command,
            params=params,
            output=self.output,
            derivative=derivative,
            policy=policy,
            initial_modes=modes,
        )


@jax_dataclass
class PILevelLoopParams:
    kp: jax.Array
    ki: jax.Array
    ff: jax.Array
    low: jax.Array
    high: jax.Array
    mode: jax.Array
    local_setpoint: jax.Array
    manual_output: jax.Array | None = None
    setpoint_weight: jax.Array = field(default_factory=lambda: jnp.asarray(1.0))


@dataclass(frozen=True)
class PILevelLoop:
    modes: LoopModeCodes

    def reset(self, key: jax.Array, params: PILevelLoopParams) -> PIControllerState:
        del params
        return pi_reset(key)

    def update(
        self,
        state: PIControllerState,
        measurement: jax.Array,
        setpoint: jax.Array,
        params: PILevelLoopParams,
        dt: jax.Array,
    ) -> tuple[PIControllerState, jax.Array]:
        selected = self.modes.setpoint(params.mode, setpoint, params.local_setpoint)
        controller_params = PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.ff,
            output_min=params.low,
            output_max=params.high,
            setpoint_weight=params.setpoint_weight,
        )
        manual = self.modes.is_manual(params.mode)
        next_state, output = pi_step(state, measurement, selected, controller_params, dt, hold=manual)
        if params.manual_output is not None:
            tracked_state = track_output(state, measurement, selected, params.manual_output, controller_params)
            next_state = PIControllerState(integral=jnp.where(manual, tracked_state.integral, next_state.integral))
            output = jnp.where(manual, jnp.clip(params.manual_output, params.low, params.high), output)
        return next_state, output
