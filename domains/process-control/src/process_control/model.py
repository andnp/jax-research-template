from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np

from process_control._jax_dataclass import jax_dataclass
from process_control.flowsheet import ContinuousInput, Flowsheet, FlowsheetReport, Port
from process_control.instrumentation import (
    ControllerInstrument,
    IntegratedActuator,
    IntervalActuator,
    SensorInstrument,
)
from process_control.integration import DEFAULT_BUDGET, PROJECTION, AdvanceBudget, Integrator
from process_control.integration_records import AdvanceStatus, IntegrationContext
from process_control.measurements import ActuatorOutput, IntervalIntegral, MeasurementReference
from process_control.streams import Stream
from process_control.unit_registry import convert_unit, unit_definition, validate_unit


@dataclass(frozen=True)
class FieldSpec:
    shape: tuple[int, ...]
    unit: str | tuple[str, ...]
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]

    def __post_init__(self) -> None:
        validate_unit(self.unit)
        low = np.broadcast_to(np.asarray(self.low), self.shape)
        high = np.broadcast_to(np.asarray(self.high), self.shape)
        if np.any(~np.isfinite(low)) or np.any(~np.isfinite(high)) or np.any(low > high):
            raise ValueError("spec bounds must be finite and satisfy low <= high elementwise")
        if isinstance(self.unit, tuple) and len(self.unit) != (self.shape[0] if self.shape else 1):
            raise ValueError("component units must match the leading field dimension")


@dataclass(frozen=True)
class ActionSpec:
    name: str
    shape: tuple[int, ...]
    unit: str
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]
    field_unit: str
    field_low: float | tuple[float, ...]
    field_high: float | tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_name(self.name, "action")
        FieldSpec(self.shape, self.unit, self.low, self.high)
        FieldSpec(self.shape, self.field_unit, self.field_low, self.field_high)
        if unit_definition(self.unit).dimension != unit_definition(self.field_unit).dimension:
            raise ValueError(f"action {self.name!r} unit {self.unit!r} does not match field unit {self.field_unit!r}")


@dataclass(frozen=True)
class ExogenousSpec:
    """An input declaration whose low/high values describe plausibility, not a hard validity gate."""

    name: str
    target: str
    field_unit: str | None
    shape: tuple[int, ...] | None = None
    unit: str | None = None
    low: float | tuple[float, ...] | None = None
    high: float | tuple[float, ...] | None = None
    fields: Mapping[str, FieldSpec] | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name, "exogenous")
        _validate_name(self.target, "exogenous target")
        is_signal = self.shape is not None or self.unit is not None or self.low is not None or self.high is not None
        if is_signal == (self.fields is not None):
            raise ValueError("exogenous spec must declare either signal fields or stream fields")
        if is_signal:
            if self.shape is None or self.unit is None or self.low is None or self.high is None:
                raise ValueError("signal exogenous specs need shape, unit, and bounds")
            if self.field_unit is None:
                raise ValueError("signal exogenous specs need a field unit")
            FieldSpec(self.shape, self.unit, self.low, self.high)
            if unit_definition(self.unit).dimension != unit_definition(self.field_unit).dimension:
                raise ValueError(f"exogenous {self.name!r} unit {self.unit!r} does not match field unit {self.field_unit!r}")
        else:
            if self.field_unit is not None:
                raise ValueError("stream exogenous specs derive field units from their fields")
            if set(self.fields or {}) != {"flow", "components", "temperature_k", "pressure_pa"}:
                raise ValueError("stream exogenous fields must be flow, components, temperature_k, and pressure_pa")


@dataclass(frozen=True)
class SensorSpec:
    name: str
    shape: tuple[int, ...]
    unit: str
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        _validate_name(self.name, "sensor")
        FieldSpec(self.shape, self.unit, self.low, self.high)
        _validate_name(self.source, "sensor source")


@dataclass(frozen=True)
class Interface:
    actions: tuple[ActionSpec, ...]
    exogenous: tuple[ExogenousSpec, ...]
    sensors: tuple[SensorSpec, ...]

    def __post_init__(self) -> None:
        for label, specs in (("action", self.actions), ("exogenous", self.exogenous), ("sensor", self.sensors)):
            names = tuple(spec.name for spec in specs)
            if len(set(names)) != len(names):
                raise ValueError(f"{label} names must be unique, got {names}")


@jax_dataclass
class Params:
    nodes: dict[str, object]
    instruments: dict[str, object]


@jax_dataclass
class _RuntimeState:
    plant: Mapping[str, object]
    inlets: Mapping[str, Stream]
    inputs: Mapping[str, jax.Array]
    streams: Mapping[Port, Stream]
    context: IntegrationContext
    sensor_states: dict[str, object]
    actuator_states: dict[str, object]
    controller_states: dict[str, object]
    sensors: dict[str, jax.Array]
    step_count: jax.Array


@jax_dataclass
class Handle:
    _state: _RuntimeState


@jax_dataclass
class StepStatus:
    integration_status: jax.Array
    reason: jax.Array
    event_index: jax.Array
    completed_time_h: jax.Array
    retries: jax.Array
    segments: jax.Array
    location_iterations: jax.Array
    transitions: jax.Array
    plant_valid: jax.Array
    sensors_valid: jax.Array
    exogenous_valid: jax.Array
    exogenous_in_range: jax.Array
    held_last_good: jax.Array
    substep_sensors: Mapping[str, jax.Array] = field(default_factory=dict)
    action_clipped: Mapping[str, jax.Array] = field(default_factory=dict)
    # Plant-shaped: projected minus pre-projection state, summed over accepted substeps.
    projection_delta: Mapping[str, object] = field(default_factory=dict)
    ledger_quadratures: Mapping[str, Mapping[str, jax.Array]] = field(default_factory=dict)


@dataclass(frozen=True)
class InspectionValue:
    value: object
    unit: str | None


class Model(Protocol):
    @property
    def specs(self) -> Interface: ...

    def default_params(self, *, allow_unfitted: bool = False) -> Params: ...

    def init(self, key: jax.Array, params: Params, exogenous: Mapping[str, object]) -> tuple[Handle, dict[str, jax.Array], StepStatus]: ...

    def step(
        self,
        handle: Handle,
        action: Mapping[str, jax.Array],
        exogenous: Mapping[str, object],
        key: jax.Array,
        params: Params,
        *,
        capture_substeps: bool = False,
    ) -> tuple[Handle, dict[str, jax.Array], StepStatus]: ...

    def inspect(self, handle: Handle) -> Mapping[str, InspectionValue]: ...


class StateEstimationModel(Protocol):
    def estimation_values(self, handle: Handle, params: Params) -> Mapping[str, jax.Array]: ...

    def replace_estimation_values(
        self, handle: Handle, params: Params, updates: Mapping[str, jax.Array]
    ) -> tuple[Handle, Params]: ...


@dataclass(frozen=True)
class _Sensor:
    """A measurement as the kernel samples it: an instrument reading a reference."""

    instrument: SensorInstrument
    shape: tuple[int, ...]
    unit: str
    reference: MeasurementReference | IntervalIntegral
    reference_unit: str | None = None


@dataclass(frozen=True)
class _Direct:
    """Hands each command straight to its signal; the state is the last command, starting at the initial command."""

    def reset(self, params: jax.Array) -> jax.Array:
        return params

    def apply(self, state: jax.Array, command: jax.Array, params: jax.Array, dt: jax.Array) -> tuple[jax.Array, jax.Array]:
        del state, params, dt
        return command, command

    def commit(self, state: jax.Array, realized: jax.Array, params: jax.Array) -> jax.Array:
        del state, params
        return realized

    def output(self, state: jax.Array) -> jax.Array:
        return state


@dataclass(frozen=True)
class _Actuator:
    """An actuator realizing a routed signal, commanded by an action, a loop or neither (held at its output)."""

    actuator: IntervalActuator | IntegratedActuator
    unit: str
    field_unit: str
    action: str | None = None
    active_signal: str | None = None


@dataclass(frozen=True)
class _Loop:
    """A controller driving an actuator's signal from a measurement toward its setpoint action or local setpoint."""

    controller: ControllerInstrument
    measurement: str
    actuator: str
    setpoint_action: str | None
    param_signals: Mapping[str, str]


@dataclass(frozen=True, eq=False)
class BoundModel:
    """A plant bound to its interface and instruments; build it with `Plant.bind`.

    Instruments are keyed by their parameter names: sensors by measurement, actuators by routed signal, loops by name.
    """

    flowsheet: Flowsheet
    specs: Interface
    sensors: Mapping[str, _Sensor]
    actuators: Mapping[str, _Actuator]
    loops: Mapping[str, _Loop]
    instrument_params: Mapping[str, object]
    control_period: float
    substeps: int
    initial_state: Callable[[Params, Mapping[str, Stream]], Mapping[str, object]]
    initial_modes: Mapping[str, bool | int]
    budget: AdvanceBudget = DEFAULT_BUDGET
    integrator: Integrator = "rk4"
    unresolved_fitted: tuple[str, ...] = ()

    def default_params(self, *, allow_unfitted: bool = False) -> Params:
        if self.unresolved_fitted and not allow_unfitted:
            raise ValueError(
                f"model has unresolved Fitted parameters {self.unresolved_fitted}; pass allow_unfitted=True to use their initial values"
            )
        return Params(
            nodes={name: node.params for name, node in self.flowsheet.nodes.items()},
            instruments=dict(self.instrument_params),
        )

    def init(
        self, key: jax.Array, params: Params, exogenous: Mapping[str, object]
    ) -> tuple[Handle, dict[str, jax.Array], StepStatus]:
        self._validate_params(params)
        inlets, inputs, exogenous_valid, exogenous_in_range = self._resolve_exogenous(exogenous)
        plant = self.initial_state(params, inlets)
        context = self.flowsheet.initial_context(self.initial_modes)
        actuator_states: dict[str, object] = {}
        for name, actuator in self.actuators.items():
            actuator_params = params.instruments[name]
            if actuator.active_signal is not None:
                actuator_params = _with_signals(actuator_params, {"active": inputs[actuator.active_signal] >= 0.5})
            actuator_states[name] = actuator.actuator.reset(actuator_params)
        for name, actuator in self.actuators.items():
            output = actuator.actuator.output(actuator_states[name])
            inputs[name] = convert_unit(output, actuator.unit, actuator.field_unit)
        sensor_inputs = inputs | _actuator_output_values(self.actuators, actuator_states)
        parameterized = _parameterized_flowsheet(self.flowsheet, params)
        initial_checks = parameterized._guarded_system(inlets, inputs | context.modes).check(plant, context)
        plant_valid = ~(initial_checks.hard | initial_checks.continuation)
        safe_plant = parameterized._sanitize(
            plant, {name: ~plant_valid for name in parameterized.nodes}
        )
        initial_report = parameterized.report(safe_plant, inlets, inputs | context.modes)
        sensor_states: dict[str, object] = {}
        sensors: dict[str, jax.Array] = {}
        for index, (name, sensor) in enumerate(self.sensors.items()):
            truth = _sensor_truth(sensor, safe_plant, inlets, sensor_inputs, initial_report, None)
            sensor_key = jax.random.fold_in(key, index)
            state = sensor.instrument.reset(truth, sensor_key, params.instruments[name])
            sensor_states[name] = state
            sensors[name] = sensor.instrument.reading(state)
        controller_states = {
            name: loop.controller.reset(jax.random.fold_in(key, len(sensor_states) + index), params.instruments[name])
            for index, (name, loop) in enumerate(self.loops.items())
        }
        state = _RuntimeState(
            plant=plant,
            inlets=inlets,
            inputs=inputs,
            streams=initial_report.streams,
            context=context,
            sensor_states=sensor_states,
            actuator_states=actuator_states,
            controller_states=controller_states,
            sensors=sensors,
            step_count=jnp.asarray(0, dtype=jnp.int32),
        )
        sensors_valid = jnp.all(jnp.stack([jnp.all(jnp.isfinite(value)) for value in sensors.values()])) if sensors else jnp.asarray(True)
        valid = plant_valid & sensors_valid & exogenous_valid
        status_code = jnp.where(valid, AdvanceStatus.SUCCESS, AdvanceStatus.INVALID_INITIAL_STATE)
        handle = Handle(state)
        return handle, self._observations(sensors), _status(
            status_code,
            held=jnp.asarray(False),
            completed=jnp.asarray(0.0),
            plant_valid=plant_valid,
            sensors_valid=sensors_valid,
            exogenous_valid=exogenous_valid,
            exogenous_in_range=exogenous_in_range,
            reason=initial_checks.reason,
            action_clipped={spec.name: jnp.asarray(False) for spec in self.specs.actions},
            projection_delta=jax.tree.map(jnp.zeros_like, plant),
            ledger_quadratures={
                ledger.name: {
                    rate: jnp.zeros((), dtype=jnp.asarray(jax.tree.leaves(plant)[0]).dtype)
                    for rate in ledger.units
                }
                for ledger in self.flowsheet.ledgers
            },
        )

    def step(
        self,
        handle: Handle,
        action: Mapping[str, jax.Array],
        exogenous: Mapping[str, object],
        key: jax.Array,
        params: Params,
        *,
        capture_substeps: bool = False,
    ) -> tuple[Handle, dict[str, jax.Array], StepStatus]:
        """Apply one control interval, optionally sampling sensors at every nominal substep.

        Captured sensor adapters advance by `control_period / substeps`; the reported reading remains
        the last captured substep reading. With capture disabled, sensor sampling follows the original
        one-sample-per-control-interval path.
        """
        self._validate_params(params)
        if set(action) != {spec.name for spec in self.specs.actions}:
            raise ValueError(f"actions must be exactly {sorted(spec.name for spec in self.specs.actions)}, got {sorted(action)}")
        for spec in self.specs.actions:
            action_value = jnp.asarray(action[spec.name])
            if action_value.shape != spec.shape:
                raise ValueError(f"action {spec.name!r} must have shape {spec.shape}, got {action_value.shape}")
        raw_field_actions = {
            spec.name: convert_unit(action[spec.name], spec.unit, spec.field_unit) for spec in self.specs.actions
        }
        source_actions = {
            spec.name: jnp.clip(jnp.asarray(action[spec.name]), jnp.asarray(spec.low), jnp.asarray(spec.high))
            for spec in self.specs.actions
        }
        field_actions = {spec.name: convert_unit(source_actions[spec.name], spec.unit, spec.field_unit) for spec in self.specs.actions}
        action_clipped = {
            spec.name: jnp.any(
                (raw_field_actions[spec.name] < jnp.asarray(spec.field_low))
                | (raw_field_actions[spec.name] > jnp.asarray(spec.field_high))
            )
            for spec in self.specs.actions
        }
        action = {
            spec.name: jnp.clip(field_actions[spec.name], jnp.asarray(spec.field_low), jnp.asarray(spec.field_high))
            for spec in self.specs.actions
        }
        inlets, inputs, exogenous_valid, exogenous_in_range = self._resolve_exogenous(exogenous)
        commands: dict[str, jax.Array] = {}
        controller_states = dict(handle._state.controller_states)
        for name, loop in self.loops.items():
            setpoint = action[loop.setpoint_action] if loop.setpoint_action is not None else jnp.zeros(())
            controller_params = params.instruments[name]
            if loop.param_signals:
                controller_params = _with_signals(
                    controller_params, {parameter: inputs[signal] for parameter, signal in loop.param_signals.items()}
                )
            new_state, command = loop.controller.update(
                controller_states[name],
                handle._state.sensors[loop.measurement],
                setpoint,
                controller_params,
                jnp.asarray(self.control_period),
            )
            controller_states[name] = new_state
            commands[loop.actuator] = command
        for name, actuator in self.actuators.items():
            if actuator.action is not None:
                commands[name] = source_actions[actuator.action]
        actuators_valid = (
            jnp.all(jnp.stack([jnp.all(jnp.isfinite(command)) for command in commands.values()]))
            if commands
            else jnp.asarray(True)
        )
        actuator_states = dict(handle._state.actuator_states)
        continuous_inputs: dict[str, ContinuousInput] = {}
        continuous_actuators: dict[str, ContinuousInput] = {}
        for name, actuator in self.actuators.items():
            adapter = actuator.actuator
            command = commands.get(name, adapter.output(actuator_states[name]))
            actuator_params = params.instruments[name]
            if actuator.active_signal is not None:
                active = inputs[actuator.active_signal] >= 0.5
                command = jnp.where(active, command, jnp.zeros_like(command))
                actuator_params = _with_signals(actuator_params, {"active": active})
            if isinstance(adapter, IntegratedActuator):
                state_name = f"actuator.{name}"
                signal = adapter.continuous_input(state_name, name, actuator_states[name], command, actuator_params)
                if signal.state_name != state_name or signal.signal != name:
                    raise ValueError(f"continuous actuator {name!r} returned mismatched state or signal names")
                continuous_inputs[state_name] = signal
                continuous_actuators[name] = signal
                inputs[name] = convert_unit(signal.output(signal.state), actuator.unit, actuator.field_unit)
            else:
                new_state, realized = adapter.apply(
                    actuator_states[name], command, actuator_params, jnp.asarray(self.control_period)
                )
                actuator_states[name] = new_state
                inputs[name] = convert_unit(realized, actuator.unit, actuator.field_unit)
        parameterized = _parameterized_flowsheet(self.flowsheet, params)
        advanced = parameterized.advance(
            handle._state.plant,
            inlets,
            inputs,
            self.control_period,
            self.substeps,
            handle._state.context,
            self.budget,
            self.integrator,
            observe_projection=_observe_projection,
            capture_substeps=capture_substeps,
            continuous_inputs=continuous_inputs,
        )
        def select_report_value(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(advanced.status == AdvanceStatus.SUCCESS, new, old)

        def plant_state(state: Mapping[str, object]) -> dict[str, object]:
            return {name: state[name] for name in self.flowsheet.stateful_nodes}

        def plant_context(context: IntegrationContext) -> IntegrationContext:
            return IntegrationContext({name: context.modes[name] for name in self.flowsheet.mode_ports})

        report_state = jax.tree.map(select_report_value, plant_state(advanced.state), handle._state.plant)
        report_context = jax.tree.map(select_report_value, plant_context(advanced.context), handle._state.context)
        for name, continuous in continuous_actuators.items():
            actuator_states[name] = jax.tree.map(
                select_report_value,
                advanced.state[continuous.state_name],
                handle._state.actuator_states[name],
            )
            actuator = self.actuators[name]
            inputs[continuous.signal] = convert_unit(
                actuator.actuator.output(actuator_states[name]), actuator.unit, actuator.field_unit
            )
        sensor_inputs = inputs | _actuator_output_values(self.actuators, actuator_states)
        report = parameterized.report(report_state, inlets, inputs | report_context.modes)
        for name, actuator in self.actuators.items():
            adapter = actuator.actuator
            if name in continuous_actuators or isinstance(adapter, IntegratedActuator):
                continue
            actuator_states[name] = adapter.commit(actuator_states[name], inputs[name], params.instruments[name])
        proposed_sensors: dict[str, jax.Array] = {}
        sensor_states = dict(handle._state.sensor_states)
        substep_sensors: dict[str, jax.Array] = {}
        if capture_substeps:
            if advanced.substep_states is None or advanced.substep_contexts is None or advanced.substep_quadratures is None:
                raise RuntimeError("captured advance omitted nominal substep outputs")
            captured_quadratures = advanced.substep_quadratures

            def zero_quadrature(values: jax.Array) -> jax.Array:
                return jnp.zeros_like(values[0])

            def quadrature_delta(current: jax.Array, previous: jax.Array) -> jax.Array:
                return current - previous

            zero_quadratures = jax.tree.map(zero_quadrature, captured_quadratures)

            def sample_substep(
                carry: tuple[dict[str, object], Mapping[str, Mapping[str, jax.Array]]],
                values: tuple[
                    Mapping[str, object],
                    IntegrationContext,
                    Mapping[str, Mapping[str, jax.Array]],
                    jax.Array,
                ],
            ) -> tuple[
                tuple[dict[str, object], Mapping[str, Mapping[str, jax.Array]]],
                dict[str, jax.Array],
            ]:
                current_sensor_states, previous_quadratures = carry
                plant, context, cumulative_quadratures, substep_index = values
                substep_quadratures = jax.tree.map(quadrature_delta, cumulative_quadratures, previous_quadratures)
                sampled_plant = jax.tree.map(select_report_value, plant_state(plant), handle._state.plant)
                sampled_context = jax.tree.map(select_report_value, plant_context(context), handle._state.context)
                sampled_report = parameterized.report(sampled_plant, inlets, inputs | sampled_context.modes)
                next_sensor_states = dict(current_sensor_states)
                readings: dict[str, jax.Array] = {}
                for index, (name, sensor) in enumerate(self.sensors.items()):
                    truth = _sensor_truth(
                        sensor, sampled_plant, inlets, sensor_inputs, sampled_report, substep_quadratures
                    )
                    sensor_key = jax.random.fold_in(jax.random.fold_in(key, index), substep_index)
                    new_sensor_state, reading = sensor.instrument.sample(
                        current_sensor_states[name],
                        truth,
                        params.instruments[name],
                        self.control_period / self.substeps,
                        sensor_key,
                    )
                    next_sensor_states[name] = new_sensor_state
                    readings[name] = reading
                return (next_sensor_states, cumulative_quadratures), readings

            (sensor_states, _), substep_sensors = jax.lax.scan(
                sample_substep,
                (sensor_states, zero_quadratures),
                (
                    advanced.substep_states,
                    advanced.substep_contexts,
                    captured_quadratures,
                    jnp.arange(self.substeps, dtype=jnp.int32),
                ),
            )
            proposed_sensors = {name: readings[-1] for name, readings in substep_sensors.items()}
        for index, (name, sensor) in enumerate(self.sensors.items()):
            if capture_substeps and not isinstance(sensor.reference, IntervalIntegral):
                continue
            # A captured delta covers only one substep. Sample the full integral
            # from the pre-step instrument state so capture preserves the interval reading.
            truth = _sensor_truth(sensor, report_state, inlets, sensor_inputs, report, advanced.quadratures)
            new_sensor_state, reading = sensor.instrument.sample(
                handle._state.sensor_states[name], truth, params.instruments[name], self.control_period,
                jax.random.fold_in(key, index),
            )
            sensor_states[name] = new_sensor_state
            proposed_sensors[name] = reading
        sensors_valid = jnp.all(jnp.stack([jnp.all(jnp.isfinite(value)) for value in proposed_sensors.values()])) if proposed_sensors else jnp.asarray(True)
        success = (advanced.status == AdvanceStatus.SUCCESS) & sensors_valid & exogenous_valid & actuators_valid
        proposed = _RuntimeState(
            plant=report_state,
            inlets=inlets,
            inputs=inputs,
            streams=report.streams,
            context=report_context,
            sensor_states=sensor_states,
            actuator_states=actuator_states,
            controller_states=controller_states,
            sensors=proposed_sensors,
            step_count=handle._state.step_count + 1,
        )
        def choose(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(success, new, old)

        selected = jax.tree.map(choose, proposed, handle._state)
        new_handle = Handle(selected)
        status = StepStatus(
            integration_status=advanced.status,
            reason=advanced.checks.reason,
            event_index=advanced.checks.event_index,
            completed_time_h=advanced.completed_time_h,
            retries=advanced.checks.retries,
            segments=advanced.checks.segments,
            location_iterations=advanced.checks.location_iterations,
            transitions=advanced.checks.transitions,
            plant_valid=advanced.status == AdvanceStatus.SUCCESS,
            sensors_valid=sensors_valid,
            exogenous_valid=exogenous_valid,
            exogenous_in_range=exogenous_in_range,
            held_last_good=~success,
            substep_sensors=substep_sensors,
            action_clipped=action_clipped,
            projection_delta=advanced.quadratures[PROJECTION],
            ledger_quadratures={
                ledger: {
                    rate: jnp.where(success, value, jnp.zeros_like(value))
                    for rate, value in rates.items()
                }
                for ledger, rates in advanced.quadratures.items()
                if ledger != PROJECTION
            },
        )
        return new_handle, self._observations(selected.sensors), status

    def inspect(self, handle: Handle) -> Mapping[str, InspectionValue]:
        inspected = {f"plant.{name}": InspectionValue(value, None) for name, value in handle._state.plant.items()}
        for name, value in handle._state.sensors.items():
            inspected[f"sensor.{name}.reading"] = InspectionValue(value, self.sensors[name].unit)
        inspected.update({f"sensor.{name}.state": InspectionValue(value, None) for name, value in handle._state.sensor_states.items()})
        inspected.update({f"actuator.{name}.state": InspectionValue(value, None) for name, value in handle._state.actuator_states.items()})
        inspected.update({f"controller.{name}.state": InspectionValue(value, None) for name, value in handle._state.controller_states.items()})
        inspected.update({f"input.{name}": InspectionValue(value, None) for name, value in handle._state.inputs.items()})
        inspected.update({f"inlet.{name}": InspectionValue(value, None) for name, value in handle._state.inlets.items()})
        inspected.update({f"stream.{port.node}.{port.port}": InspectionValue(value, None) for port, value in handle._state.streams.items()})
        inspected.update({f"context.{name}": InspectionValue(value, None) for name, value in handle._state.context.modes.items()})
        inspected["step_count"] = InspectionValue(handle._state.step_count, None)
        return inspected

    def estimation_values(self, handle: Handle, params: Params) -> Mapping[str, jax.Array]:
        values: dict[str, jax.Array] = {}
        for name, state in handle._state.plant.items():
            values.update(_estimation_tree_values(f"plant.{name}", state))
        values.update(_estimation_tree_values("params", params))
        return values

    def replace_estimation_values(
        self, handle: Handle, params: Params, updates: Mapping[str, jax.Array]
    ) -> tuple[Handle, Params]:
        plant = dict(handle._state.plant)
        remaining = dict(updates)
        for name, state in plant.items():
            prefix = f"plant.{name}"
            plant[name], selected = _replace_estimation_tree(prefix, state, remaining)
            remaining = selected
        params, remaining = _replace_estimation_tree("params", params, remaining)
        if remaining:
            raise ValueError(f"unknown estimation coordinates: {sorted(remaining)}")
        updated_state = replace(handle._state, plant=plant)
        return Handle(updated_state), params

    def _validate_params(self, params: Params) -> None:
        if set(params.nodes) != set(self.flowsheet.nodes):
            raise ValueError(f"node params must be exactly {sorted(self.flowsheet.nodes)}, got {sorted(params.nodes)}; add missing node entries and remove unknown ones")
        expected = {*self.sensors, *self.actuators, *self.loops}
        if set(params.instruments) != expected:
            raise ValueError(f"instrument params must be exactly {sorted(expected)}, got {sorted(params.instruments)}; add missing instrument entries and remove unknown ones")

    def _observations(self, values: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        return {spec.name: values[spec.source] for spec in self.specs.sensors}

    def _resolve_exogenous(
        self, values: Mapping[str, object]
    ) -> tuple[dict[str, Stream], dict[str, jax.Array], jax.Array, jax.Array]:
        expected = {spec.name for spec in self.specs.exogenous}
        if set(values) != expected:
            raise ValueError(f"exogenous values must be exactly {sorted(expected)}, got {sorted(values)}")
        inlets: dict[str, Stream] = {}
        inputs: dict[str, jax.Array] = {}
        validity: list[jax.Array] = []
        in_range: list[jax.Array] = []
        for spec in self.specs.exogenous:
            value = values[spec.name]
            if spec.fields is not None:
                fields = value
                if not isinstance(fields, Mapping) or set(fields) != set(spec.fields):
                    raise ValueError(f"stream {spec.name!r} must provide fields {sorted(spec.fields)}")
                resolved_fields: dict[str, jax.Array] = {}
                for field_name, field_spec in spec.fields.items():
                    field_value = jnp.asarray(fields[field_name])
                    if field_value.shape != field_spec.shape:
                        raise ValueError(
                            f"stream {spec.name!r} field {field_name!r} must have shape {field_spec.shape}, got {field_value.shape}"
                        )
                    field_value, field_valid, field_in_range = _bounded_exogenous_value(field_value, field_spec)
                    resolved_fields[field_name] = field_value
                    validity.append(field_valid)
                    in_range.append(field_in_range)
                port = self.flowsheet.external_inlets[spec.target]
                port_spec = self.flowsheet.nodes[port.node].unit.inlet_ports[port.port]
                inlets[spec.target] = Stream(
                    flow=resolved_fields["flow"],
                    components=resolved_fields["components"],
                    temperature_k=resolved_fields["temperature_k"],
                    pressure_pa=resolved_fields["pressure_pa"],
                    schema=port_spec.schema,
                    phase=port_spec.phase,
                )
            else:
                signal = jnp.asarray(value)
                if signal.shape != spec.shape:
                    raise ValueError(f"exogenous signal {spec.name!r} must have shape {spec.shape}, got {signal.shape}")
                if spec.shape is None or spec.unit is None or spec.low is None or spec.high is None:
                    raise ValueError(f"exogenous signal {spec.name!r} requires bounds")
                if spec.field_unit is None:
                    raise ValueError(f"exogenous signal {spec.name!r} requires a field unit")
                signal, signal_valid, signal_in_range = _bounded_exogenous_value(
                    signal, FieldSpec(spec.shape, spec.unit, spec.low, spec.high)
                )
                validity.append(signal_valid)
                in_range.append(signal_in_range)
                inputs[spec.target] = convert_unit(signal, spec.unit, spec.field_unit)
        exogenous_valid = jnp.all(jnp.stack(validity)) if validity else jnp.asarray(True)
        exogenous_in_range = jnp.all(jnp.stack(in_range)) if in_range else jnp.asarray(True)
        return inlets, inputs, exogenous_valid, exogenous_in_range


def _bind(
    flowsheet: Flowsheet,
    specs: Interface,
    sensors: Mapping[str, _Sensor],
    actuators: Mapping[str, _Actuator],
    loops: Mapping[str, _Loop],
    instrument_params: Mapping[str, object],
    control_period: float,
    substeps: int,
    initial_state: Callable[[Params, Mapping[str, Stream]], Mapping[str, object]],
    initial_modes: Mapping[str, bool | int],
    budget: AdvanceBudget = DEFAULT_BUDGET,
    integrator: Integrator = "rk4",
    unresolved_fitted: tuple[str, ...] = (),
) -> BoundModel:
    """Bind a compiled plant; only `Plant.bind` calls this, with records it derives from the plant's declarations."""
    if control_period <= 0 or substeps <= 0:
        raise ValueError("control_period and substeps must be positive")
    if set(initial_modes) != set(flowsheet.mode_ports):
        raise ValueError(f"initial modes must be exactly {sorted(flowsheet.mode_ports)}, got {sorted(initial_modes)}")
    ledger_units = {ledger.name: ledger.units for ledger in flowsheet.ledgers}
    for name, sensor in sensors.items():
        if isinstance(sensor.reference, IntervalIntegral):
            if sensor.reference.ledger not in ledger_units:
                raise ValueError(f"sensor {name!r} targets unknown ledger {sensor.reference.ledger!r}")
            if sensor.reference.rate not in ledger_units[sensor.reference.ledger]:
                raise ValueError(f"sensor {name!r} targets unknown ledger rate {sensor.reference.rate!r}")
    return BoundModel(
        flowsheet, specs, sensors, actuators, loops, instrument_params, control_period, substeps, initial_state,
        initial_modes, budget, integrator,
        unresolved_fitted,
    )


def _with_signals(params: object, values: Mapping[str, jax.Array]) -> object:
    """Instrument parameters with the named fields replaced by this step's signal values."""
    if not is_dataclass(params) or isinstance(params, type):
        raise TypeError(f"parameters fed by signals must be a dataclass instance, got {type(params).__name__}")
    return replace(params, **values)


def _actuator_output_values(actuators: Mapping[str, _Actuator], states: Mapping[str, object]) -> dict[str, jax.Array]:
    return {ActuatorOutput(name).key: actuator.actuator.output(states[name]) for name, actuator in actuators.items()}


def _sensor_truth(
    sensor: _Sensor,
    plant: Mapping[str, object],
    inlets: Mapping[str, object],
    inputs: Mapping[str, jax.Array],
    report: FlowsheetReport,
    quadratures: Mapping[str, Mapping[str, jax.Array]] | None,
) -> jax.Array:
    reader = sensor.reference
    if isinstance(reader, IntervalIntegral):
        if quadratures is None:
            return jnp.zeros(sensor.shape)
        if reader.ledger not in quadratures:
            raise ValueError(f"unknown sensor ledger {reader.ledger!r}")
        try:
            value = quadratures[reader.ledger][reader.rate]
        except KeyError as error:
            raise ValueError(f"unknown sensor ledger rate {reader.rate!r}") from error
    else:
        value = reader.resolve(plant, inlets, inputs, report)
    if sensor.reference_unit is not None:
        return convert_unit(value, sensor.reference_unit, sensor.unit)
    return value


def _estimation_tree_values(prefix: str, tree: object) -> dict[str, jax.Array]:
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    values: dict[str, jax.Array] = {}
    for path, leaf in path_leaves:
        suffix = jax.tree_util.keystr(path)
        name = f"{prefix}{suffix}"
        value = jnp.asarray(leaf)
        values[name] = value
    return values


def _replace_estimation_tree[T](
    prefix: str, tree: T, updates: Mapping[str, jax.Array]
) -> tuple[T, dict[str, jax.Array]]:
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(tree)
    remaining = dict(updates)
    leaves: list[object] = []
    for path, leaf in path_leaves:
        name = f"{prefix}{jax.tree_util.keystr(path)}"
        replacement = remaining.pop(name, None)
        if replacement is None:
            leaves.append(leaf)
            continue
        value = jnp.asarray(replacement)
        original = jnp.asarray(leaf)
        if value.shape != original.shape:
            raise ValueError(f"estimation coordinate {name!r} must have shape {original.shape}, got {value.shape}")
        leaves.append(value.astype(original.dtype))
    return jax.tree_util.tree_unflatten(treedef, leaves), remaining


def _status(
    status: jax.Array,
    held: jax.Array,
    completed: jax.Array,
    plant_valid: jax.Array,
    sensors_valid: jax.Array,
    exogenous_valid: jax.Array,
    exogenous_in_range: jax.Array,
    reason: jax.Array,
    action_clipped: Mapping[str, jax.Array],
    projection_delta: Mapping[str, object],
    ledger_quadratures: Mapping[str, Mapping[str, jax.Array]],
) -> StepStatus:
    return StepStatus(
        integration_status=jnp.asarray(status, dtype=jnp.int32),
        reason=jnp.asarray(reason, dtype=jnp.int32),
        event_index=jnp.asarray(-1, dtype=jnp.int32),
        completed_time_h=completed,
        retries=jnp.asarray(0, dtype=jnp.int32),
        segments=jnp.asarray(0, dtype=jnp.int32),
        location_iterations=jnp.asarray(0, dtype=jnp.int32),
        transitions=jnp.asarray(0, dtype=jnp.int32),
        plant_valid=jnp.asarray(plant_valid),
        sensors_valid=jnp.asarray(sensors_valid),
        exogenous_valid=jnp.asarray(exogenous_valid),
        exogenous_in_range=jnp.asarray(exogenous_in_range),
        held_last_good=jnp.asarray(held),
        action_clipped=action_clipped,
        projection_delta=projection_delta,
        ledger_quadratures=ledger_quadratures,
    )


def _observe_projection(raw: Mapping[str, object], projected: Mapping[str, object]) -> Mapping[str, jax.Array]:
    return jax.tree.map(jnp.subtract, projected, raw)


def _bounded_exogenous_value(value: jax.Array, spec: FieldSpec) -> tuple[jax.Array, jax.Array, jax.Array]:
    low = jnp.asarray(spec.low)
    high = jnp.asarray(spec.high)
    dtype = jnp.result_type(value, low, high)
    value = value.astype(dtype)
    low = low.astype(dtype)
    high = high.astype(dtype)
    finite = jnp.isfinite(value)
    valid = jnp.all(finite)
    in_range = jnp.all(finite & (value >= low) & (value <= high))
    safe = jnp.where(finite, value, jax.lax.stop_gradient(low))
    return safe, valid, in_range


def _parameterized_flowsheet(flowsheet: Flowsheet, params: Params):
    if set(params.nodes) != set(flowsheet.nodes):
        raise ValueError(f"node params must be exactly {sorted(flowsheet.nodes)}, got {sorted(params.nodes)}")
    nodes = {name: replace(node, params=params.nodes[name]) for name, node in flowsheet.nodes.items()}
    return replace(flowsheet, nodes=nodes)


def _validate_name(name: str, label: str) -> None:
    if not name or name.strip() != name:
        raise ValueError(f"{label} name must be non-empty and trimmed, got {name!r}")
