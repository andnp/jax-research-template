from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import override

import jax
import jax.numpy as jnp
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, LaggedActuatorState
from process_control.actuators.lagged import reset as lagged_actuator_reset
from process_control.actuators.lagged import step as lagged_actuator_step
from process_control.components import ComponentSchema
from process_control.controllers.derivative import DerivativeParams, DerivativeState
from process_control.controllers.derivative import step as derivative_step
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, track_output
from process_control.controllers.pi_controller import step as pi_step
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams, PIDLoopState
from process_control.flowsheet import ContinuousInput, FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    LoopBinding,
    PassthroughInstrument,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
)
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import CheckResult, check_result
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.plants.activated_sludge import BSM1_LAYOUT, activated_sludge_flowsheet, settled_state
from process_control.plants.bsm1_totalizer import BSM1Totalizer, BSM1TotalizerState
from process_control.streams import Stream
from process_control.units.layered_settler import blanket_height, reactor_solids, settler_solids

from process_control_benchmarks.bsm1.config import BSM1Config, Fixed, Loop, Open

HANDLES = ("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w")
HANDLE_LIMITS = {
    **dict.fromkeys(HANDLES[:5], (0.0, 15.0)),
    "q_a": (0.0, 92230.0 / 24.0),
    "q_r": (0.0, 36892.0 / 24.0),
    "q_w": (0.0, 1844.6 / 24.0),
}
OPEN_LOOP_REACTORS = (
    (30.0, 2.8082, 1149.1183, 82.1349, 2551.7631, 148.3886, 448.8459, 0.0042984, 5.3699, 7.9179, 1.2166, 5.2849, 4.9277),
    (30.0, 1.4588, 1149.1182, 76.3862, 2553.3824, 148.3083, 449.5167, 6.3132e-05, 3.6619, 8.3445, 0.88207, 5.0291, 5.0802),
    (30.0, 1.1495, 1149.1182, 64.8549, 2557.1288, 148.9404, 450.4123, 1.7184, 6.5408, 5.548, 0.82889, 4.3924, 4.6748),
    (30.0, 0.99532, 1149.1182, 55.694, 2559.18, 149.5262, 451.3087, 2.4289, 9.299, 2.9674, 0.76679, 3.879, 4.2935),
    (30.0, 0.88949, 1149.1182, 49.3056, 2559.341, 149.7963, 452.2051, 0.49094, 10.4152, 1.7334, 0.68828, 3.5272, 4.1256),
)
OPEN_LOOP_LAYER_TSS = (6393.9599, 356.0738, 356.0738, 356.0738, 356.0738, 356.0738, 68.9779, 29.5402, 18.1132, 12.4969)
TOTALIZER_FIELDS = tuple(BSM1TotalizerState.__dataclass_fields__)


OPEN_LOOP_HANDLES = (0.0, 0.0, 10.0, 10.0, 3.5, 55338.0 / 24.0, 18446.0 / 24.0, 385.0 / 24.0)
_OBSERVATION_SENSORS = {
    **dict.fromkeys(("oxygen_3", "oxygen_4", "oxygen_5"), (1.0 / 60.0, 0.0, 10.0, 0.25)),
    **dict.fromkeys(("s_nox_2", "s_nox_5", "s_nh_5", "effluent_s_nh"), (1.0 / 6.0, 0.0, 20.0, 0.5)),
    "effluent_tss": (1.0 / 60.0, 0.0, 200.0, 5.0),
    "influent_flow": (1.0 / 60.0, 0.0, 100000.0 / 24.0, 2500.0 / 24.0),
    "influent_s_nh": (1.0 / 6.0, 0.0, 50.0, 1.25),
    "mlss": (1.0 / 60.0, 0.0, 10000.0, 250.0),
    "underflow_tss": (1.0 / 60.0, 0.0, 10000.0, 250.0),
    "blanket_height": (1.0 / 60.0, 0.0, 5.0, 0.125),
}
_OBSERVATION_SOURCE_NAMES = {
    "reactor_3.s_o": "oxygen_3",
    "reactor_4.s_o": "oxygen_4",
    "reactor_5.s_o": "oxygen_5",
    "reactor_2.s_nox": "s_nox_2",
    "reactor_5.s_nox": "s_nox_5",
    "reactor_5.s_nh": "s_nh_5",
    "effluent.s_nh": "effluent_s_nh",
    "effluent.tss": "effluent_tss",
    "influent.flow": "influent_flow",
    "influent.s_nh": "influent_s_nh",
    "reactor_5.tss": "mlss",
    "settler.underflow.tss": "underflow_tss",
    "settler.blanket_height": "blanket_height",
}


class BSM1Pump:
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
class BSM1KLAActuator:
    initial_output: float

    def reset(self, params: None) -> LaggedActuatorState:
        del params
        return lagged_actuator_reset(jnp.asarray(self.initial_output), BSM1_KLA_ACTUATOR)

    def apply(
        self, state: LaggedActuatorState, command: jax.Array, params: None, dt: jax.Array
    ) -> tuple[LaggedActuatorState, jax.Array]:
        del params
        return lagged_actuator_step(state, command, BSM1_KLA_ACTUATOR, dt)

    def commit(self, state: LaggedActuatorState, realized: jax.Array, params: None) -> LaggedActuatorState:
        del realized, params
        return state

    def output(self, state: LaggedActuatorState) -> jax.Array:
        return state.stages[-1]

    def continuous_input(
        self,
        state_name: str,
        signal: str,
        state: LaggedActuatorState,
        command: jax.Array,
        params: None,
    ) -> ContinuousInput[LaggedActuatorState, None]:
        def no_checks(
            current: LaggedActuatorState,
            inputs: Mapping[str, jax.Array],
            actuator_params: None,
            modes: Mapping[str, jax.Array],
        ) -> CheckResult:
            del current, inputs, actuator_params, modes
            return check_result(())

        def derivative(
            current: LaggedActuatorState,
            actuator_command: jax.Array,
            actuator_params: None,
            modes: Mapping[str, jax.Array],
        ) -> LaggedActuatorState:
            del actuator_params, modes
            target = jnp.clip(actuator_command, BSM1_KLA_ACTUATOR.low, BSM1_KLA_ACTUATOR.high)
            inputs = jnp.concatenate((target[None], current.stages[:-1]))
            time_constant = jnp.asarray(BSM1_KLA_ACTUATOR.time_constant, dtype=current.stages.dtype)
            return LaggedActuatorState(stages=(inputs - current.stages) / time_constant)

        return ContinuousInput(
            state_name=state_name,
            signal=signal,
            state=state,
            command=command,
            params=params,
            output=self.output,
            derivative=derivative,
            policy=IntegrationPolicy((), no_checks, finite_state=True),
        )


@dataclass(frozen=True, kw_only=True)
class BSM1PIDLoopInstrument(PIDLoopInstrument):
    initial_measurement: float
    initial_output: float
    tracking_time_h: float | None

    @override
    def reset(self, key: jax.Array, params: PIDLoopParams) -> PIDLoopState:
        state = super().reset(key, params)
        controller_params = PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.feedforward,
            output_min=params.output_low,
            output_max=params.output_high,
            tracking_time=self.tracking_time_h,
        )
        controller_state = track_output(
            state.pi,
            jnp.asarray(self.initial_measurement),
            params.local_setpoint,
            jnp.asarray(self.initial_output),
            controller_params,
        )
        return PIDLoopState(controller_state, state.derivative, jnp.asarray(self.initial_output))

    @override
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
        controller_params = PIControllerParams(
            kp=params.kp,
            ki=params.ki,
            ff=params.feedforward + derivative,
            output_min=params.output_low,
            output_max=params.output_high,
            tracking_time=self.tracking_time_h,
        )
        controller_state, output = pi_step(
            state.pi, measurement, selected_setpoint, controller_params, dt, hold=manual
        )
        output = jnp.where(manual, state.output, output)
        return PIDLoopState(controller_state, derivative_state, output), output


def build_bsm1_model(config: BSM1Config | None = None) -> BoundModel:
    if not jax.config.jax_enable_x64:
        raise RuntimeError("BSM1 needs float64 so its slow particulate states continue to move over long horizons")
    selected = BSM1Config() if config is None else config
    base = activated_sludge_flowsheet(BSM1_LAYOUT)
    performance = BSM1Totalizer(
        BSM1_LAYOUT.biology.schema,
        BSM1_LAYOUT.biology.composition_matrix(BSM1_LAYOUT.biology.kinetics_params),
        BSM1_LAYOUT.volumes,
    )
    nodes = {**base.nodes, "performance": Node(performance, None, {name: name for name in performance.input_ports})}
    connections = [
        (source, inlet)
        for inlet, source in base.sources.items()
        if isinstance(source, Port)
    ]
    connections.extend(
        (
            (Port("settler", "effluent"), Port("performance", "effluent")),
            (Port("sludge_split", "waste"), Port("performance", "waste")),
        )
    )
    flowsheet = build_flowsheet(
        nodes,
        connections,
        base.external_inlets,
        {"effluent": Port("performance", "out_effluent"), "waste": Port("performance", "out_waste")},
    )
    schema = BSM1_LAYOUT.biology.schema
    signals = {name: InputSignalSpec((), "h-1" if name.startswith("kla_") else "m3/h") for name in HANDLES}
    signals.update(
        {
            "q_underflow": InputSignalSpec((), "m3/h"),
            "temperature": InputSignalSpec((), "°C"),
            "temperature_k": InputSignalSpec((), "K"),
            "influent_flow": InputSignalSpec((), "m3/h"),
        }
    )
    sensors = {
        **{
            f"reactor_{index}_state": SensorBinding(
                PassthroughInstrument(),
                f"reactor_{index}.state",
                f"reactor_{index}_state",
                (len(schema.names),),
                "g/m3",
                lambda plant, _inlets, _inputs, _report, name=f"reactor_{index}": _plant_array(plant, name),
            )
            for index in range(1, 6)
        },
        "oxygen_3": _sensor("reactor_3.s_o", "mg O2/L", 0.0, 20.0, lambda plant, _inlets, _inputs, _report: _plant_array(plant, "reactor_3")[schema.index("s_o")]),
        "oxygen_4": _sensor("reactor_4.s_o", "mg O2/L", 0.0, 20.0, lambda plant, _inlets, _inputs, _report: _plant_array(plant, "reactor_4")[schema.index("s_o")]),
        "oxygen_5": _sensor("reactor_5.s_o", "mg O2/L", 0.0, 20.0, lambda plant, _inlets, _inputs, _report: _plant_array(plant, "reactor_5")[schema.index("s_o")]),
        "s_nox_2": _sensor(
            "reactor_2.s_nox", "mg N/L", 0.0, 100.0, lambda plant, _inlets, _inputs, _report: _nox(plant, schema, 2)
        ),
        "s_nox_5": _sensor(
            "reactor_5.s_nox", "mg N/L", 0.0, 100.0, lambda plant, _inlets, _inputs, _report: _nox(plant, schema, 5)
        ),
        "s_nh_5": _sensor("reactor_5.s_nh", "mg N/L", 0.0, 100.0, lambda plant, _inlets, _inputs, _report: _plant_array(plant, "reactor_5")[schema.index("s_nh")]),
        "effluent_s_nh": _sensor("effluent.s_nh", "mg N/L", 0.0, 100.0, lambda _plant, _inlets, _inputs, report: report.outlets["effluent"].components[schema.index("s_nh")]),
        "effluent_tss": _sensor("effluent.tss", "mg/L", 0.0, 200.0, lambda _plant, _inlets, _inputs, report: schema.tss(report.outlets["effluent"].components)),
        "effluent_flow": _sensor("effluent.flow", "m3/h", 0.0, 1e6, lambda _plant, _inlets, _inputs, report: report.outlets["effluent"].flow),
        "influent_flow": _sensor("influent.flow", "m3/h", 0.0, 1e6, lambda _plant, inlets, _inputs, _report: _inlet_stream(inlets).flow),
        "influent_s_nh": _sensor("influent.s_nh", "mg N/L", 0.0, 100.0, lambda _plant, inlets, _inputs, _report: _inlet_stream(inlets).components[schema.index("s_nh")]),
        "mlss": _sensor("reactor_5.tss", "mg/L", 0.0, 1e5, lambda plant, _inlets, _inputs, _report: schema.tss(_plant_array(plant, "reactor_5"))),
        "underflow_tss": _sensor(
            "settler.underflow.tss",
            "mg/L",
            0.0,
            1e5,
            lambda _plant, _inlets, _inputs, report: schema.tss(
                report.streams[Port("settler", "underflow")].components
            ),
        ),
        "blanket_height": _sensor(
            "settler.blanket_height",
            "m",
            0.0,
            4.0,
            lambda plant, _inlets, _inputs, _report: blanket_height(
                schema.tss(_plant_array(plant, "settler")), BSM1_LAYOUT.settler, 1500.0
            ),
        ),
        "solids_inventory_kg": _sensor(
            "solids_inventory_kg",
            "kg",
            0.0,
            1e12,
            lambda plant, _inlets, _inputs, _report: (
                reactor_solids(
                    jnp.stack([_plant_array(plant, f"reactor_{index}") for index in range(1, 6)]),
                    jnp.asarray(BSM1_LAYOUT.volumes),
                    schema,
                )
                + settler_solids(_plant_array(plant, "settler"), BSM1_LAYOUT.settler, schema)
            )
            / 1000.0,
        ),
        "temperature_h": _totalizer_sensor("temperature_h"),
        "temperature": SensorBinding(
            ResponseAnalyzerInstrument(order=2, noise_period_h=selected.control_interval_h),
            "temperature",
            "temperature_analyzer",
            (),
            "°C",
            lambda _plant, _inlets, inputs, _report: inputs["temperature"],
        ),
        **{name: _totalizer_sensor(name) for name in TOTALIZER_FIELDS},
    }
    active_loop = any(isinstance(drive, Loop) for drive in selected.drives.values())
    seen_open_actions: set[str] = set()
    actuated_handles = {name for name, drive in selected.drives.items() if isinstance(drive, Loop)}
    for name, drive in selected.drives.items():
        if isinstance(drive, Open) and drive.action not in seen_open_actions:
            actuated_handles.add(name)
            seen_open_actions.add(drive.action)
    loop_measurements = {
        drive.measurement for drive in selected.drives.values() if isinstance(drive, Loop)
    }
    if active_loop and "s_nox_2" in loop_measurements:
        sensors["s_nox_2"] = SensorBinding(
            ResponseAnalyzerInstrument(order=8, noise_period_h=selected.control_interval_h),
            "reactor_2.s_nox",
            "s_nox_2_analyzer",
            (),
            "mg N/L",
            lambda plant, _inlets, _inputs, _report: _nox(plant, schema, 2),
        )
    if active_loop and "oxygen_5" in loop_measurements:
        sensors["oxygen_5"] = SensorBinding(
            ResponseAnalyzerInstrument(order=2, noise_period_h=selected.control_interval_h),
            "reactor_5.s_o",
            "oxygen_5_analyzer",
            (),
            "mg O2/L",
            lambda plant, _inlets, _inputs, _report: _plant_array(plant, "reactor_5")[schema.index("s_o")],
        )
    for name in HANDLES:
        unit = _scalar_signal_unit(signals[name])
        is_actuated = name in actuated_handles
        sensor_source = f"actuator.{name}.output" if is_actuated else name
        sensors[name] = SensorBinding(
            PassthroughInstrument(), name, name, (), unit,
            lambda _plant, _inlets, inputs, _report, source=sensor_source: inputs[source],
        )
    actuators: dict[str, ActuatorBinding] = {}
    loops: dict[str, LoopBinding] = {}
    instrument_params: dict[str, object] = {
        binding.params_name: None for binding in sensors.values()
    }
    instrument_params.update(
        {
            f"{name}_analyzer": ResponseAnalyzerParams(
                jnp.asarray(t90_h),
                jnp.asarray(low),
                jnp.asarray(high),
                jnp.asarray(noise if selected.sensor_noise else 0.0),
                jnp.asarray(0.0),
            )
            for name, (t90_h, low, high, noise) in _OBSERVATION_SENSORS.items()
            if f"{name}_analyzer" in instrument_params
        }
    )
    action_specs: list[ActionSpec] = []
    exogenous_drives: list[ExogenousSpec] = []
    action_names: set[str] = set()
    actuator_initial: dict[str, jax.Array] = {}
    for index, name in enumerate(HANDLES):
        unit = _scalar_signal_unit(signals[name])
        drive = selected.drives[name]
        initial_output = OPEN_LOOP_HANDLES[index]
        if isinstance(drive, Fixed):
            initial_output = drive.value
            exogenous_drives.append(_drive_signal_spec(name))
        elif isinstance(drive, Open):
            if drive.action in action_names:
                exogenous_drives.append(_drive_signal_spec(name))
            else:
                action_names.add(drive.action)
                adapter = BSM1KLAActuator(initial_output) if name.startswith("kla_") else BSM1Pump()
                actuators[name] = ActuatorBinding(
                    adapter,
                    name,
                    f"{name}_pump",
                    (),
                    unit,
                    continuous=adapter.continuous_input if isinstance(adapter, BSM1KLAActuator) else None,
                )
                actuator_initial[name] = jnp.asarray(initial_output)
                action_specs.append(ActionSpec(drive.action, (), unit, *HANDLE_LIMITS[name], f"actuator.{name}"))
        else:
            initial_output = drive.initial_output
            adapter = BSM1KLAActuator(initial_output) if name.startswith("kla_") else BSM1Pump()
            actuators[name] = ActuatorBinding(
                adapter,
                name,
                f"{name}_pump",
                (),
                unit,
                continuous=adapter.continuous_input if isinstance(adapter, BSM1KLAActuator) else None,
            )
            actuator_initial[name] = jnp.asarray(initial_output)
            setpoint_action = drive.setpoint.action if isinstance(drive.setpoint, Open) else None
            setpoint_drive = drive.setpoint if isinstance(drive.setpoint, Open) else None
            mode = 1 if setpoint_action is not None else 0
            loop_params_name = f"{name}_loop"
            loops[name] = LoopBinding(
                BSM1PIDLoopInstrument(
                    modes=LoopModeCodes(remote=1, local=0),
                    initial_measurement=_initial_measurement(drive.measurement, schema),
                    initial_output=drive.initial_output,
                    tracking_time_h=drive.tracking_time_h,
                ),
                drive.measurement,
                name,
                setpoint_action,
                loop_params_name,
                (),
                sensors[drive.measurement].unit,
            )
            setpoint = drive.setpoint.value if isinstance(drive.setpoint, Fixed) else 0.0
            instrument_params[loop_params_name] = PIDLoopParams(
                kp=jnp.asarray(drive.kp),
                ki=jnp.asarray(drive.ki),
                kd=jnp.asarray(0.0),
                feedforward=jnp.asarray(drive.feedforward),
                output_low=jnp.asarray(HANDLE_LIMITS[name][0]),
                output_high=jnp.asarray(HANDLE_LIMITS[name][1]),
                mode=jnp.asarray(mode, jnp.int32),
                local_setpoint=jnp.asarray(setpoint),
            )
            if setpoint_action is not None:
                if setpoint_action in action_names:
                    raise ValueError(f"duplicate BSM1 action name {setpoint_action!r}")
                action_names.add(setpoint_action)
                setpoint_low = 0.0 if setpoint_drive is None or setpoint_drive.low is None else setpoint_drive.low
                setpoint_high = 100.0 if setpoint_drive is None or setpoint_drive.high is None else setpoint_drive.high
                action_specs.append(
                    ActionSpec(
                        setpoint_action,
                        (),
                        loops[name].setpoint_unit,
                        setpoint_low,
                        setpoint_high,
                        f"loop.{name}",
                    )
                )
    instrument_params.update({f"{name}_pump": value for name, value in actuator_initial.items()})
    instrument_params.update({binding.params_name: None for binding in sensors.values() if binding.params_name not in instrument_params})
    if "s_nox_2_analyzer" in instrument_params:
        instrument_params["s_nox_2_analyzer"] = ResponseAnalyzerParams(
            jnp.asarray(1.0 / 6.0),
            jnp.asarray(0.0),
            jnp.asarray(20.0),
            jnp.asarray(0.5 if selected.sensor_noise else 0.0),
            jnp.asarray(0.0),
        )
    if "oxygen_5_analyzer" in instrument_params:
        instrument_params["oxygen_5_analyzer"] = ResponseAnalyzerParams(
            jnp.asarray(1.0 / 60.0),
            jnp.asarray(0.0),
            jnp.asarray(10.0),
            jnp.asarray(0.25 if selected.sensor_noise else 0.0),
            jnp.asarray(0.0),
        )
    if "temperature_analyzer" in instrument_params:
        instrument_params["temperature_analyzer"] = ResponseAnalyzerParams(
            jnp.asarray(1.0 / 60.0),
            jnp.asarray(5.0),
            jnp.asarray(35.0),
            jnp.asarray(0.5 if selected.sensor_noise else 0.0),
            jnp.asarray(0.0),
        )
    instrumentation = Instrumentation(
        sensors=sensors,
        actuators=actuators,
        loops=loops,
        signals=signals,
        default_params=instrument_params,
    )
    component_high = tuple(10000.0 for _ in schema.names)
    influent_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 1e6),
        "components": FieldSpec((len(schema.names),), tuple(basis.unit for basis in schema.bases), tuple(0.0 for _ in component_high), component_high),
        "temperature_k": FieldSpec((), "K", 273.15, 323.15),
        "pressure_pa": FieldSpec((), "Pa", 101325.0, 101325.0),
    }
    fixed_and_duplicate = tuple(exogenous_drives)
    specs = Interface(
        exogenous=(
            ExogenousSpec("influent", "influent", fields=influent_fields),
            ExogenousSpec("q_underflow", "q_underflow", (), "m3/h", 0.0, 1e6),
            ExogenousSpec("influent_flow", "influent_flow", (), "m3/h", 0.0, 1e6),
            ExogenousSpec("temperature", "temperature", (), "°C", 0.0, 35.0),
            ExogenousSpec("temperature_k", "temperature_k", (), "K", 273.15, 323.15),
            *fixed_and_duplicate,
        ),
        actions=tuple(action_specs),
        sensors=tuple(SensorSpec(name, binding.shape, binding.unit, 0.0, 1e12, name) for name, binding in sensors.items()),
    )

    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        zeros = BSM1TotalizerState(
            jnp.asarray(0.0),
            jnp.zeros((len(schema.names),)),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.zeros((5,)),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        )
        return {**settled_state(BSM1_LAYOUT, jnp.asarray(OPEN_LOOP_REACTORS), jnp.asarray(OPEN_LOOP_LAYER_TSS)), "performance": zeros}

    return bind(
        flowsheet,
        instrumentation,
        specs,
        selected.control_interval_h,
        selected.substeps,
        initial_state,
        {},
        integrator=selected.integrator,
    )


def _sensor(
    name: str,
    unit: str,
    low: float,
    high: float,
    read: Callable[[Mapping[str, object], Mapping[str, object], Mapping[str, jax.Array], FlowsheetReport], jax.Array],
) -> SensorBinding:
    del low, high
    sensor_name = _OBSERVATION_SOURCE_NAMES.get(name, name)
    if sensor_name in _OBSERVATION_SENSORS:
        return SensorBinding(
            ResponseAnalyzerInstrument(order=8 if sensor_name in {"s_nox_2", "s_nox_5", "s_nh_5", "effluent_s_nh", "influent_s_nh"} else 2),
            name,
            f"{sensor_name}_analyzer",
            (),
            unit,
            read,
        )
    return SensorBinding(PassthroughInstrument(), name, name, (), unit, read)


def _drive_signal_spec(name: str) -> ExogenousSpec:
    low, high = HANDLE_LIMITS[name]
    unit = "h-1" if name.startswith("kla_") else "m3/h"
    return ExogenousSpec(f"drive_{name}", name, (), unit, low, high)


def _scalar_signal_unit(signal: InputSignalSpec) -> str:
    unit = signal.unit
    if not isinstance(unit, str):
        raise ValueError("BSM1 handle signals must declare one scalar unit")
    return unit


def _plant_array(plant: Mapping[str, object], name: str) -> jax.Array:
    state = plant[name]
    if not isinstance(state, jax.Array):
        raise TypeError(f"plant state {name!r} must be an array")
    return state


def _inlet_stream(inlets: Mapping[str, object]) -> Stream:
    stream = inlets["influent"]
    if not isinstance(stream, Stream):
        raise TypeError("influent inlet must be a Stream")
    return stream


def _nox(plant: Mapping[str, object], schema: ComponentSchema, reactor: int) -> jax.Array:
    state = _plant_array(plant, f"reactor_{reactor}")
    return state[schema.index("s_no")]


def _initial_measurement(name: str, schema: ComponentSchema) -> float:
    if name == "s_nox_2":
        return OPEN_LOOP_REACTORS[1][schema.index("s_no")]
    if name == "oxygen_5":
        return OPEN_LOOP_REACTORS[4][schema.index("s_o")]
    raise ValueError(f"unsupported initial BSM1 loop measurement: {name!r}")


def _totalizer_sensor(name: str) -> SensorBinding:
    def read(
        plant: Mapping[str, object],
        _inlets: Mapping[str, object],
        _inputs: Mapping[str, jax.Array],
        _report: FlowsheetReport,
    ) -> jax.Array:
        totalizer = plant["performance"]
        if not isinstance(totalizer, BSM1TotalizerState):
            raise TypeError("performance node state must be a BSM1TotalizerState")
        return getattr(totalizer, name)

    units = {
        "effluent_flow_m3": "m3",
        "effluent_load_g": "g",
        "effluent_quality_kg": "kg",
        "aeration_kwh": "kWh",
        "pumping_kwh": "kWh",
        "mixing_kwh": "kWh",
        "waste_solids_kg": "kg",
        "limit_violation_h": "h",
        "kla_h": "1",
        "q_a_m3": "m3",
        "q_r_m3": "m3",
        "q_w_m3": "m3",
        "influent_flow_m3": "m3",
        "temperature_h": "°C·h",
    }
    shape = (len(BSM1_LAYOUT.biology.schema.names),) if name == "effluent_load_g" else (5,) if name == "kla_h" else ()
    return SensorBinding(PassthroughInstrument(), name, name, shape, units[name], read)
