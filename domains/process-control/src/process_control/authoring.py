"""Declarations that compile an equipment graph into the process-control kernel."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from process_control.components import ComponentSchema
from process_control.controllers.pid_instrument import PIDLoopInstrument
from process_control.fields import InputFieldSpec, Phase, StreamField
from process_control.flowsheet import Flowsheet, Node, Port, RhsEvaluation, SampledInputs, build_flowsheet
from process_control.instrumentation import (
    ControllerInstrument,
    IntegratedActuator,
    IntervalActuator,
    PassthroughInstrument,
    SensorInstrument,
)
from process_control.integration import DEFAULT_BUDGET, AdvanceBudget, Integrator
from process_control.integration_policy import IntegrationPolicy
from process_control.inventory import IdentityChart
from process_control.ledger import LedgerSpec
from process_control.measurements import (
    ActuatorOutput,
    ConstantReference,
    DiagnosticReference,
    IndexReference,
    IntervalIntegral,
    MeasurementReference,
    RatioReference,
    ScaleReference,
    SignalReference,
    StateReference,
    StreamLocation,
    StreamReference,
    SumReference,
    TotalSolidsReference,
    TupleReference,
    UnitBearingReference,
)
from process_control.model import (
    ActionSpec,
    BoundModel,
    ExogenousSpec,
    FieldSpec,
    Interface,
    Params,
    SensorSpec,
    _Actuator,
    _bind,
    _Direct,
    _Loop,
    _Sensor,
)
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.unit_registry import convert_unit, integrated_unit, label_for, unit_definition
from process_control.units.contract import ContinuousUnit, InputFields
from process_control.units.holdup import VariableHoldup


@runtime_checkable
class _ComponentSchemaOwner(Protocol):
    schema: ComponentSchema


@dataclass(frozen=True)
class EquipmentPort:
    equipment: str
    port: str

    def __post_init__(self) -> None:
        if not self.equipment or not self.port:
            raise ValueError("equipment and port names must not be empty")


@dataclass(frozen=True)
class Exogenous:
    """A boundary signal supplied with each step, valid within [low, high] elementwise over its shape."""

    name: str
    unit: str
    low: float | tuple[float, ...]
    high: float | tuple[float, ...]
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("exogenous name must not be empty")
        unit_definition(self.unit)
        if self.shape:
            FieldSpec(self.shape, self.unit, self.low, self.high)
            return
        if isinstance(self.low, tuple) or isinstance(self.high, tuple):
            raise ValueError(f"exogenous {self.name!r} has vector bounds but no shape")
        _check_bounds(f"exogenous {self.name!r}", self.low, self.high)


@dataclass(frozen=True)
class Action:
    """A command the consumer sets each interval, clipped to [low, high], realized through an actuator.

    Without an actuator the command reaches the port directly, starting at `params` when given, else at low. While an
    `active` input is below
    0.5 the actuator is commanded to zero and its parameters' `active` field is false.
    """

    name: str
    unit: str
    low: float | None = None
    high: float | None = None
    actuator: IntervalActuator | IntegratedActuator | None = None
    params: object = None
    active: Exogenous | None = None
    output_unit: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("action name must not be empty")
        unit_definition(self.unit)
        if self.output_unit is not None:
            unit_definition(self.output_unit)
        _check_bounds(f"action {self.name!r}", self.low, self.high)
        _check_active(f"action {self.name!r}", self.active)


@dataclass(frozen=True)
class Setting:
    """A fixed input, such as a fixed-speed pump's flow or an ambient temperature."""

    value: float
    unit: str

    def __post_init__(self) -> None:
        unit_definition(self.unit)


@dataclass(frozen=True)
class PIDLoop:
    """A loop driving its port's actuator from a measurement toward a setpoint.

    Without an actuator the loop's output reaches the port directly, starting at `actuator_params`. Without a setpoint
    action the loop follows the local setpoint in its parameters. The controller is a PID by
    default; any controller instrument fits, such as an on/off valve. `param_inputs` replace the named controller
    parameters with boundary signals each step, such as an operator's mode or manual output. `active` gates the
    loop's actuator as it does an action's.
    """

    name: str
    measurement: str
    unit: str
    params: object
    actuator: IntervalActuator | IntegratedActuator | None
    actuator_params: object = None
    setpoint: Action | None = None
    controller: ControllerInstrument = field(default_factory=PIDLoopInstrument)
    param_inputs: Mapping[str, Exogenous] = field(default_factory=dict)
    active: Exogenous | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.measurement:
            raise ValueError("loop and measurement names must not be empty")
        unit_definition(self.unit)
        if self.actuator is None and self.actuator_params is None:
            raise ValueError(f"loop {self.name!r} without an actuator needs its initial output as actuator_params")
        if self.setpoint is not None and self.setpoint.actuator is not None:
            raise ValueError(f"loop {self.name!r} setpoint is a target, not an actuated command")
        _check_active(f"loop {self.name!r}", self.active)


type EquipmentInput = Action | Exogenous | Setting | PIDLoop


class TransferTiming(Enum):
    INTEGRATION_STAGE = "integration_stage"
    INTERVAL_START = "interval_start"


@runtime_checkable
class HeldOutlets(Protocol):
    """Equipment whose named outlets hold an interval-start sample, mapped to the input port carrying it."""

    @property
    def held_outlets(self) -> Mapping[str, str]: ...

    def sample(self, state: object, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: object) -> Mapping[str, jax.Array]: ...


@dataclass(frozen=True)
class Transfer:
    source: EquipmentPort
    target: EquipmentPort
    timing: TransferTiming = TransferTiming.INTEGRATION_STAGE


@dataclass(frozen=True)
class Inlet:
    """A boundary stream supplied with each step at a port; binding needs (low, high) bounds on every field.

    Flow is in m3/h for a liquid port and mol/h for a gas port; components follow the port's bases.
    """

    port: EquipmentPort
    flow: tuple[float, float] | None = None
    components: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    temperature_k: tuple[float, float] | None = None
    pressure_pa: tuple[float, float] | None = None


@dataclass(frozen=True)
class Measurement:
    """A typed reading of the plant through an instrument; observed readings need [low, high] to bind."""

    name: str
    reference: MeasurementReference | IntervalIntegral
    unit: str
    low: float | None = None
    high: float | None = None
    instrument: SensorInstrument = field(default_factory=PassthroughInstrument)
    params: object = None
    observed: bool = True
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("measurement name must not be empty")
        unit_definition(self.unit)
        _check_bounds(f"measurement {self.name!r}", self.low, self.high)


@dataclass(frozen=True)
class Fitted:
    """A parameter's initial value and calibration metadata at its equipment declaration."""

    value: float
    bounds: tuple[float, float]
    scale: float = 1.0
    group: str | None = None
    unit: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.value) or len(self.bounds) != 2 or not all(isfinite(bound) for bound in self.bounds):
            raise ValueError("fitted value and bounds must be finite")
        if self.bounds[0] > self.bounds[1] or not self.bounds[0] <= self.value <= self.bounds[1]:
            raise ValueError("fitted value must lie within ordered bounds")
        if not isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("fitted scale must be finite and positive")
        if self.group == "" or self.source == "":
            raise ValueError("fitted group and source must not be empty")
        if self.unit is not None:
            unit_definition(self.unit)

    def coordinate(self, name: str, path: str) -> ParameterCoordinate:
        return ParameterCoordinate(
            name=name,
            path=path,
            lower=self.bounds[0],
            upper=self.bounds[1],
            scale=self.scale,
            group=self.group,
            unit=self.unit,
            source=self.source,
        )


@dataclass(frozen=True)
class Equipment:
    name: str
    unit: ContinuousUnit
    params: object
    policy: IntegrationPolicy
    inputs: Mapping[str, EquipmentInput] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("equipment name must not be empty")
        for port, declared in self.inputs.items():
            if not port or not isinstance(declared, (Action, Exogenous, Setting, PIDLoop)):
                raise ValueError("equipment inputs must map non-empty ports to Action, Exogenous, Setting or PIDLoop declarations")
        for group in self.unit.evaluation_groups:
            if len(group.input_names) != 1 or len(group.outputs) != 1 or group.reads or group.reads_state:
                continue
            port, output = group.input_names[0], group.outputs[0]
            declared = self.inputs.get(port)
            if declared is None or output.field is not StreamField.COMPONENTS:
                continue
            bases = {basis.unit for basis in self.unit.outlet_ports[output.port].schema.bases}
            if bases != {declared.unit}:
                raise ValueError(f"{self.name}.{port} is declared in {declared.unit!r} but sets {output.port!r} components in {sorted(bases)}")


@dataclass(frozen=True)
class Plant:
    equipment: tuple[Equipment, ...]
    transfers: tuple[Transfer, ...]
    inlets: Mapping[str, Inlet]
    outlets: Mapping[str, EquipmentPort]
    measurements: tuple[Measurement, ...] = ()
    ledgers: tuple[LedgerSpec[Mapping[str, object], RhsEvaluation], ...] = ()

    def __post_init__(self) -> None:
        names = tuple(item.name for item in self.equipment)
        if not names or len(set(names)) != len(names):
            raise ValueError("plant equipment names must be non-empty and unique")
        measurement_names = tuple(item.name for item in self.measurements)
        if len(measurement_names) != len(set(measurement_names)):
            raise ValueError("measurement names must be unique")
        known = set(names)
        for measurement in self.measurements:
            reference = measurement.reference
            while isinstance(reference, ScaleReference):
                reference = reference.source
            if isinstance(reference, StateReference) and reference.equipment not in known:
                raise ValueError(f"measurement {measurement.name!r} refers to unknown equipment {reference.equipment!r}")

    def compile(self) -> Flowsheet:
        held = {item.name: _held_outlets(item.unit) for item in self.equipment}
        for transfer in self.transfers:
            source = transfer.source
            sampled = source.port in held.get(source.equipment, {})
            if sampled != (transfer.timing is TransferTiming.INTERVAL_START):
                clock = "holds an interval-start sample" if sampled else "is resolved at integration stages"
                raise ValueError(
                    f"transfer {source.equipment}.{source.port} -> {transfer.target.equipment}.{transfer.target.port} "
                    f"is declared {transfer.timing.value} but its source {clock}"
                )
        routes, _, _ = self._input_signals()
        nodes: dict[str, Node] = {}
        for item in self.equipment:
            sampled = (*held[item.name].values(), *_sampled_inputs(item.unit))
            sampler = item.unit if isinstance(item.unit, (HeldOutlets, SampledInputs)) and sampled else None
            nodes[item.name] = Node(
                item.unit,
                _initial_values(item.params),
                inputs=routes[item.name],
                policy=item.policy,
                step_sampler=sampler,
                sampled_inputs=sampled,
            )
        connections = tuple(
            (Port(transfer.source.equipment, transfer.source.port), Port(transfer.target.equipment, transfer.target.port))
            for transfer in self.transfers
        )
        return build_flowsheet(
            nodes,
            connections,
            {name: Port(inlet.port.equipment, inlet.port.port) for name, inlet in self.inlets.items()},
            {name: Port(source.equipment, source.port) for name, source in self.outlets.items()},
            self.ledgers,
        )

    def bind(
        self,
        control_period: tuple[float, str],
        substeps: int,
        initial_state: Callable[[Params, Mapping[str, Stream]], Mapping[str, object]],
        initial_modes: Mapping[str, bool | int] | None = None,
        integrator: Integrator = "rk4",
        budget: AdvanceBudget = DEFAULT_BUDGET,
    ) -> BoundModel:
        """Bind the compiled plant with an interface and instruments generated from its declarations.

        Modes start at 0 unless given. Actuator parameters are named after their port signal, and loop and
        measurement parameters after the declaration, so names must not collide.
        """
        flowsheet = self.compile()
        actuators: dict[str, _Actuator] = {}
        loops: dict[str, _Loop] = {}
        measured = {measurement.name for measurement in self.measurements}
        actions: list[ActionSpec] = []
        exogenous = [_inlet_spec(name, inlet, flowsheet) for name, inlet in self.inlets.items()]
        _, declarations, shared = self._input_signals()
        input_fields = self._input_fields()
        active_signals = {
            shared[declared.active.name]
            for declared in declarations.values()
            if isinstance(declared, (Action, PIDLoop)) and declared.active is not None
        }
        parameter_units: dict[str, str] = {}
        measurement_units = {measurement.name: measurement.unit for measurement in self.measurements}
        for declared in declarations.values():
            if not isinstance(declared, PIDLoop):
                continue
            if declared.measurement not in measurement_units:
                raise ValueError(f"loop {declared.name!r} measures undeclared {declared.measurement!r}")
            parameter_units_for_loop = declared.controller.parameter_units(
                declared.unit, measurement_units[declared.measurement]
            )
            for parameter, exogenous_input in declared.param_inputs.items():
                if parameter not in parameter_units_for_loop:
                    raise ValueError(
                        f"controller for loop {declared.name!r} has no unit for parameter {parameter!r}"
                    )
                signal = shared[exogenous_input.name]
                unit = parameter_units_for_loop[parameter]
                previous = parameter_units.setdefault(signal, unit)
                if previous != unit:
                    raise ValueError(f"exogenous input {signal!r} targets controller parameters with different units")
        written = set(declarations)
        for signal, declared in declarations.items():
            match declared:
                case Action(name=name, unit=unit, low=low, high=high, actuator=actuator, active=active, output_unit=output_unit):
                    if low is None or high is None:
                        raise ValueError(f"action {name!r} needs low and high to bind")
                    field_unit = _scalar_input_unit(input_fields[signal], signal)
                    try:
                        field_low = float(convert_unit(low, unit, field_unit))
                        field_high = float(convert_unit(high, unit, field_unit))
                    except ValueError as error:
                        raise ValueError(
                            f"input {signal!r} for action {name!r} declares {unit!r} but its field expects {field_unit!r}"
                        ) from error
                    actuator_unit = unit if output_unit is None else output_unit
                    try:
                        convert_unit(0.0, actuator_unit, field_unit)
                    except ValueError as error:
                        raise ValueError(
                            f"actuator output for input {signal!r} uses {actuator_unit!r} but its field expects {field_unit!r}"
                        ) from error
                    actuators[signal] = _Actuator(
                        _realized(actuator), actuator_unit, field_unit, name, _signal_of(active, shared)
                    )
                    actions.append(ActionSpec(name, (), unit, low, high, field_unit, field_low, field_high))
                case Exogenous(name=name, unit=unit, low=low, high=high, shape=shape):
                    target_units: list[str] = []
                    if signal in input_fields:
                        target_units.append(_exogenous_input_unit(input_fields[signal], signal))
                    if signal in parameter_units:
                        target_units.append(parameter_units[signal])
                    if signal in active_signals:
                        target_units.append("fraction")
                    if not target_units:
                        raise ValueError(f"exogenous input {signal!r} has no SDK-owned field unit")
                    field_unit = target_units[0]
                    if any(target_unit != field_unit for target_unit in target_units[1:]):
                        raise ValueError(f"exogenous input {signal!r} has incompatible target field units {target_units}")
                    try:
                        convert_unit(0.0, unit, field_unit)
                    except ValueError as error:
                        raise ValueError(
                            f"input {signal!r} declares {unit!r} but its field expects {field_unit!r}"
                        ) from error
                    exogenous.append(ExogenousSpec(name, signal, field_unit, shape, unit, low, high))
                case Setting():
                    field_unit = _scalar_input_unit(input_fields[signal], signal)
                    actuators[signal] = _Actuator(_realized(None), unit=field_unit, field_unit=field_unit)
                case PIDLoop(
                    name=name,
                    measurement=measurement,
                    unit=unit,
                    actuator=actuator,
                    setpoint=setpoint,
                    controller=controller,
                    param_inputs=param_inputs,
                    active=active,
                ):
                    if measurement not in measured:
                        raise ValueError(f"loop {name!r} measures undeclared {measurement!r}")
                    field_unit = _scalar_input_unit(input_fields[signal], signal)
                    try:
                        convert_unit(0.0, unit, field_unit)
                    except ValueError as error:
                        raise ValueError(
                            f"input {signal!r} for loop {name!r} declares {unit!r} but its field expects {field_unit!r}"
                        ) from error
                    actuators[signal] = _Actuator(
                        _realized(actuator), active_signal=_signal_of(active, shared), unit=unit, field_unit=field_unit
                    )
                    setpoint_name = None if setpoint is None else setpoint.name
                    param_signals = {param: shared[exogenous.name] for param, exogenous in param_inputs.items()}
                    loops[name] = _Loop(controller, measurement, signal, setpoint_name, param_signals)
                    if setpoint is None:
                        continue
                    if setpoint.low is None or setpoint.high is None:
                        raise ValueError(f"loop {name!r} setpoint needs low and high to bind")
                    measurement_unit = next(item.unit for item in self.measurements if item.name == measurement)
                    try:
                        field_low = float(convert_unit(setpoint.low, setpoint.unit, measurement_unit))
                        field_high = float(convert_unit(setpoint.high, setpoint.unit, measurement_unit))
                    except ValueError as error:
                        raise ValueError(
                            f"setpoint action {setpoint.name!r} declares {setpoint.unit!r} but measurement expects {measurement_unit!r}"
                        ) from error
                    actions.append(
                        ActionSpec(
                            setpoint.name,
                            (),
                            setpoint.unit,
                            setpoint.low,
                            setpoint.high,
                            measurement_unit,
                            field_low,
                            field_high,
                        )
                    )
        for item in self.equipment:
            sampled = (*_held_outlets(item.unit).values(), *_sampled_inputs(item.unit))
            written.update(flowsheet.routes[item.name][port] for port in sampled)
        for name, routes in flowsheet.routes.items():
            for port, signal in routes.items():
                if signal not in written and signal not in flowsheet.mode_ports:
                    raise ValueError(f"input {name}.{port} has no declaration; declare it on equipment {name!r}")
        sensors: dict[str, _Sensor] = {}
        observations: list[SensorSpec] = []
        for measurement in self.measurements:
            reference_unit = _measurement_reference_unit(
                measurement.reference,
                flowsheet,
                {item.name: item.unit for item in self.equipment},
                input_fields,
                actuators,
                self.inlets,
                self.outlets,
            )
            if reference_unit is not None:
                try:
                    convert_unit(0.0, reference_unit, measurement.unit)
                except ValueError as error:
                    raise ValueError(
                        f"measurement {measurement.name!r} declares {measurement.unit!r} but its reference uses {reference_unit!r}"
                    ) from error
            sensors[measurement.name] = _Sensor(
                measurement.instrument, measurement.shape, measurement.unit, measurement.reference, reference_unit
            )
            if measurement.observed:
                if measurement.low is None or measurement.high is None:
                    raise ValueError(f"observed measurement {measurement.name!r} needs low and high to bind")
                observations.append(
                    SensorSpec(measurement.name, measurement.shape, measurement.unit, measurement.low, measurement.high, measurement.name)
                )
        instruments = self._instrument_params()
        raw_params = Params(
            nodes={item.name: item.params for item in self.equipment},
            instruments=instruments,
        )
        unresolved_fitted = tuple(
            _parameter_name(path)
            for path, value in jax.tree_util.tree_leaves_with_path(raw_params)
            if isinstance(value, Fitted)
        )
        defaults = {name: _initial_values(params) for name, params in instruments.items()}
        return _bind(
            flowsheet,
            Interface(tuple(actions), tuple(exogenous), tuple(observations)),
            sensors,
            actuators,
            loops,
            defaults,
            _hours(*control_period),
            substeps,
            initial_state,
            {mode: 0 for mode in flowsheet.mode_ports} if initial_modes is None else initial_modes,
            budget,
            integrator,
            unresolved_fitted,
        )

    def _input_signals(self) -> tuple[dict[str, dict[str, str]], dict[str, EquipmentInput], dict[str, str]]:
        """Route each declared port to its `<equipment>.<port>` signal; ports sharing an input or loop share the first port's.

        A loop's parameter input, or an action's or loop's active input, shares the signal of a port input of the same
        name, or else is `<owner>.<parameter>` or `<owner>.active`.
        Also returns each named input's signal.
        """
        routes: dict[str, dict[str, str]] = {item.name: {} for item in self.equipment}
        declarations: dict[str, EquipmentInput] = {}
        shared: dict[str, str] = {}

        def declare(label: str, signal: str, declared: EquipmentInput) -> str:
            if isinstance(declared, (Action, Exogenous, PIDLoop)):
                signal = shared.setdefault(declared.name, signal)
            first = declarations.setdefault(signal, declared)
            if first is not declared and first != declared:
                raise ValueError(f"input {label} shares the signal {signal!r} but declares it differently")
            return signal

        for item in self.equipment:
            for port, declared in item.inputs.items():
                routes[item.name][port] = declare(f"{item.name}.{port}", f"{item.name}.{port}", declared)
        for owner in [declared for declared in declarations.values() if isinstance(declared, (Action, PIDLoop))]:
            if isinstance(owner, PIDLoop):
                for param, exogenous in owner.param_inputs.items():
                    declare(f"{owner.name}.{param}", f"{owner.name}.{param}", exogenous)
            if owner.active is not None:
                declare(f"{owner.name}.active", f"{owner.name}.active", owner.active)
        return routes, declarations, shared

    def _instrument_params(self) -> dict[str, object]:
        """Instrument parameters as declared: actuators under their signal, loops and measurements under their name."""
        params: dict[str, object] = {}
        input_fields = self._input_fields()

        def declare(name: str, value: object) -> None:
            if name in params:
                raise ValueError(f"instrument {name!r} is declared twice; rename the loop or measurement")
            params[name] = value

        for signal, declared in self._input_signals()[1].items():
            match declared:
                case Action(low=low, actuator=None, params=None):
                    declare(signal, None if low is None else jnp.asarray(low))
                case Action(params=actuator_params):
                    declare(signal, actuator_params)
                case Setting(value=value, unit=unit):
                    field = input_fields[signal]
                    field_unit = _scalar_input_unit(field, signal)
                    try:
                        resolved = convert_unit(value, unit, field_unit)
                    except ValueError as error:
                        raise ValueError(f"setting on input {signal!r} declares {unit!r} but its field expects {field_unit!r}") from error
                    declare(signal, resolved)
                case Exogenous():
                    pass
                case PIDLoop(name=name, params=loop_params, actuator_params=actuator_params):
                    declare(signal, actuator_params)
                    declare(name, loop_params)
        for measurement in self.measurements:
            declare(measurement.name, measurement.params)
        return params

    def _input_fields(self) -> dict[str, InputFieldSpec]:
        routes, _, _ = self._input_signals()
        fields: dict[str, InputFieldSpec] = {}
        for item in self.equipment:
            if not isinstance(item.unit, InputFields):
                raise ValueError(f"equipment {item.name!r} must declare input field units")
            specs = item.unit.input_fields
            if set(specs) != set(item.unit.input_ports):
                raise ValueError(
                    f"equipment {item.name!r} input fields must be exactly {sorted(item.unit.input_ports)}, got {sorted(specs)}"
                )
            for port, signal in routes[item.name].items():
                spec = specs[port]
                previous = fields.setdefault(signal, spec)
                if previous != spec:
                    raise ValueError(f"input {signal!r} targets equipment fields with different shapes or units")
        return fields

    def parameter_space(self) -> ParameterSpace:
        instruments = self._instrument_params()
        source = Params(nodes={item.name: item.params for item in self.equipment}, instruments=instruments)
        template = Params(
            nodes={item.name: _initial_values(item.params) for item in self.equipment},
            instruments={name: _initial_values(params) for name, params in instruments.items()},
        )
        coordinates = tuple(
            leaf.coordinate(_parameter_name(path), jax.tree_util.keystr(path))
            for path, leaf in jax.tree_util.tree_leaves_with_path(source)
            if isinstance(leaf, Fitted)
        )
        if not coordinates:
            raise ValueError("plant declares no fitted equipment or instrument parameters")
        return ParameterSpace(coordinates, template)


def _inlet_spec(name: str, inlet: Inlet, flowsheet: Flowsheet) -> ExogenousSpec:
    if inlet.flow is None or inlet.components is None or inlet.temperature_k is None or inlet.pressure_pa is None:
        raise ValueError(f"inlet {name!r} needs bounds on every field to bind")
    port = flowsheet.nodes[inlet.port.equipment].unit.inlet_ports[inlet.port.port]
    units = tuple(basis.unit for basis in port.schema.bases)
    fields = {
        "flow": FieldSpec((), "m3/h" if port.phase is Phase.LIQUID else "mol/h", *inlet.flow),
        "components": FieldSpec((len(units),), units, *inlet.components),
        "temperature_k": FieldSpec((), "K", *inlet.temperature_k),
        "pressure_pa": FieldSpec((), "Pa", *inlet.pressure_pa),
    }
    return ExogenousSpec(name, name, None, fields=fields)


def _realized(actuator: IntervalActuator | IntegratedActuator | None) -> IntervalActuator | IntegratedActuator:
    return _Direct() if actuator is None else actuator


def _signal_of(declared: Exogenous | None, shared: Mapping[str, str]) -> str | None:
    return None if declared is None else shared[declared.name]


def _check_bounds(label: str, low: float | None, high: float | None) -> None:
    if (low is None) != (high is None):
        raise ValueError(f"{label} needs both low and high, or neither")
    if low is not None and high is not None and not (isfinite(low) and isfinite(high) and low <= high):
        raise ValueError(f"{label} bounds must be finite with low <= high")


def _check_active(label: str, active: Exogenous | None) -> None:
    if active is not None and (active.shape != () or active.unit != "fraction"):
        raise ValueError(f"{label} active input must be a scalar fraction")


def _held_outlets(unit: ContinuousUnit) -> Mapping[str, str]:
    return unit.held_outlets if isinstance(unit, HeldOutlets) else {}


def _sampled_inputs(unit: ContinuousUnit) -> tuple[str, ...]:
    return unit.sampled_input_ports if isinstance(unit, SampledInputs) else ()


def _initial_values(params: object) -> object:
    def initial_value(value: object) -> object:
        return value.value if isinstance(value, Fitted) else value

    return jax.tree_util.tree_map(initial_value, params)


def _parameter_name(path: tuple[object, ...]) -> str:
    parts = tuple(_path_part(key) for key in path)
    if len(parts) < 2 or parts[0] not in ("nodes", "instruments") or not isinstance(parts[1], str):
        raise ValueError(f"fitted parameter path is not equipment- or measurement-scoped: {jax.tree_util.keystr(path)}")
    equipment = parts[1]
    local_path = parts[2:]
    local_name = ".".join(str(part) for part in local_path)
    return f"{equipment}.{local_name}" if local_name else equipment


def _path_part(key: object) -> str | int:
    if isinstance(key, jax.tree_util.DictKey):
        if isinstance(key.key, (str, int)):
            return key.key
    elif isinstance(key, jax.tree_util.GetAttrKey):
        return key.name
    elif isinstance(key, jax.tree_util.SequenceKey):
        return key.idx
    raise TypeError(f"unsupported fitted parameter path key: {key!r}")


def _hours(value: float, unit: str) -> float:
    """Convert a period to hours in Python floats, so it keeps double precision when JAX runs in float32."""
    source, hour = unit_definition(unit), unit_definition("h")
    if source.dimension != hour.dimension:
        raise ValueError(f"control period must be a time, got {unit!r} ({source.dimension})")
    return value if unit == "h" else value * source.scale / hour.scale


def _scalar_input_unit(field: InputFieldSpec, signal: str) -> str:
    if field.shape not in ((), (1,)):
        raise ValueError(f"input {signal!r} needs a scalar field")
    if isinstance(field.unit, tuple):
        if len(field.unit) != 1:
            raise ValueError(f"input {signal!r} needs a scalar field unit")
        return field.unit[0]
    return field.unit


def _exogenous_input_unit(field: InputFieldSpec, signal: str) -> str:
    if isinstance(field.unit, str):
        return field.unit
    if not field.unit or len(set(field.unit)) != 1 or len(field.unit) != field.shape[-1]:
        raise ValueError(f"exogenous input {signal!r} needs one unit across its final dimension")
    return field.unit[0]


def _measurement_reference_unit(
    reference: MeasurementReference | IntervalIntegral,
    flowsheet: Flowsheet,
    equipment: Mapping[str, ContinuousUnit],
    input_fields: Mapping[str, InputFieldSpec],
    actuators: Mapping[str, _Actuator],
    inlets: Mapping[str, Inlet],
    outlets: Mapping[str, EquipmentPort],
) -> str | None:
    if isinstance(reference, StateReference):
        return _single_reference_unit(_state_reference_units(reference, equipment))
    if isinstance(reference, ScaleReference):
        return reference.output_unit
    if isinstance(reference, (ConstantReference, DiagnosticReference)):
        return reference.unit
    if isinstance(reference, SignalReference):
        field = input_fields.get(reference.signal)
        if field is None:
            raise ValueError(f"measurement references input {reference.signal!r} with no declared field unit")
        return _single_reference_unit(field.unit)
    if isinstance(reference, ActuatorOutput):
        try:
            return actuators[reference.signal].unit
        except KeyError as error:
            raise ValueError(f"measurement references unknown actuator output {reference.signal!r}") from error
    if isinstance(reference, StreamReference):
        if reference.location is StreamLocation.INLET:
            if not isinstance(reference.key, str):
                raise ValueError("inlet stream measurement references need a string key")
            inlet = inlets[reference.key]
            node, port, direction = inlet.port.equipment, inlet.port.port, "inlet"
        elif reference.location is StreamLocation.OUTLET:
            if not isinstance(reference.key, str):
                raise ValueError("outlet stream measurement references need a string key")
            target = outlets[reference.key]
            node, port, direction = target.equipment, target.port, "outlet"
        else:
            if not isinstance(reference.key, Port):
                raise ValueError("flowsheet stream measurement references need a Port key")
            node, port, direction = reference.key.node, reference.key.port, "outlet"
        unit = flowsheet.nodes[node].unit
        spec = (unit.inlet_ports if direction == "inlet" else unit.outlet_ports)[port]
        match reference.field:
            case StreamField.FLOW:
                return "m3/h"
            case StreamField.COMPONENTS:
                units = tuple(_component_unit(basis.unit, basis.reference) for basis in spec.schema.bases)
                if reference.component is None:
                    return _single_reference_unit(units)
                index = spec.schema.index(reference.component) if isinstance(reference.component, str) else reference.component
                return units[index]
            case StreamField.TEMPERATURE:
                return "K"
            case StreamField.PRESSURE:
                return "Pa"
    if isinstance(reference, IntervalIntegral):
        ledger = next((item for item in flowsheet.ledgers if item.name == reference.ledger), None)
        if ledger is None or reference.rate not in ledger.units:
            raise ValueError(f"interval measurement targets unknown ledger rate {reference.ledger}.{reference.rate}")
        return integrated_unit(ledger.units[reference.rate])
    if isinstance(reference, IndexReference):
        if isinstance(reference.source, StateReference):
            units = _state_reference_units(reference.source, equipment)
            owner = equipment[reference.source.equipment]
            unit = units[reference.index] if isinstance(units, tuple) else units
            if isinstance(owner, _ComponentSchemaOwner):
                return _component_unit(unit, owner.schema.bases[reference.index].reference)
            return unit
        return _measurement_reference_unit(reference.source, flowsheet, equipment, input_fields, actuators, inlets, outlets)
    if isinstance(reference, TotalSolidsReference):
        if isinstance(reference.source, StreamReference) and reference.source.field is StreamField.COMPONENTS:
            return "g/m3"
        return _measurement_reference_unit(reference.source, flowsheet, equipment, input_fields, actuators, inlets, outlets)
    if isinstance(reference, SumReference):
        units = tuple(
            _measurement_reference_unit(term, flowsheet, equipment, input_fields, actuators, inlets, outlets)
            for term in reference.terms
        )
        if not units or any(unit != units[0] for unit in units[1:]):
            raise ValueError("sum measurement references must use one identical unit")
        return units[0]
    if isinstance(reference, RatioReference):
        numerator = _measurement_reference_unit(reference.numerator, flowsheet, equipment, input_fields, actuators, inlets, outlets)
        denominator = _measurement_reference_unit(reference.denominator, flowsheet, equipment, input_fields, actuators, inlets, outlets)
        if numerator is None or denominator is None:
            raise ValueError("ratio measurement references need source units")
        numerator_definition = unit_definition(numerator)
        denominator_definition = unit_definition(denominator)
        if numerator_definition.dimension == denominator_definition.dimension:
            if numerator != denominator:
                raise ValueError("ratio measurement references must use identical source units")
            dimension = "dimensionless"
        elif denominator_definition.dimension == "volume" and numerator_definition.dimension.startswith("mass"):
            basis = numerator_definition.dimension.partition("[")[2]
            dimension = f"mass_concentration[{basis}" if basis else "mass_concentration"
        else:
            raise ValueError("ratio measurement reference output dimension is not registered")
        scale = numerator_definition.scale / denominator_definition.scale
        if dimension == "dimensionless":
            return "dimensionless"
        if dimension == "mass_concentration" and scale == 1e-3:
            return "g/m3"
        return label_for(dimension, scale)
    if isinstance(reference, TupleReference):
        # A sensor instrument consumes these heterogeneous inputs and defines the scalar output unit.
        return None
    if isinstance(reference, UnitBearingReference):
        return reference.unit
    raise ValueError(f"measurement reference {type(reference).__name__} must declare or derive a unit")


def _single_reference_unit(unit: str | tuple[str, ...]) -> str:
    if isinstance(unit, str):
        return unit
    if not unit or len(set(unit)) != 1:
        raise ValueError("one measurement cannot declare multiple reference field units")
    return unit[0]


def _component_unit(unit: str, reference: str) -> str:
    definition = unit_definition(unit)
    if definition.dimension != "mass_concentration":
        return unit
    qualified_dimension = f"mass_concentration[{reference}]"
    try:
        return label_for(qualified_dimension, definition.scale)
    except ValueError:
        return unit


def _state_reference_units(reference: StateReference, equipment: Mapping[str, ContinuousUnit]) -> str | tuple[str, ...]:
    owner = equipment[reference.equipment]
    if reference.unit is not None:
        if isinstance(reference.unit, tuple) and isinstance(owner, _ComponentSchemaOwner):
            return tuple(
                _component_unit(unit, basis.reference)
                for unit, basis in zip(reference.unit, owner.schema.bases, strict=True)
            )
        return reference.unit
    if isinstance(owner, VariableHoldup) and reference.path == ("volume_m3",):
        return "m3"
    if isinstance(owner, VariableHoldup) and reference.path == ("amount_coordinates",) and isinstance(owner.chart, IdentityChart):
        units = tuple(basis.unit.removesuffix("/m3") for basis in owner.schema.bases)
        if units and all("/m3" in basis.unit for basis in owner.schema.bases):
            return units
    raise ValueError(f"state {reference.equipment}.{reference.path!r} needs an explicit unit")
