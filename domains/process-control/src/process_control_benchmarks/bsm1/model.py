from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import jax
import jax.numpy as jnp
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, LaggedActuator
from process_control.authoring import Action, Equipment, EquipmentInput, EquipmentPort, Exogenous, Inlet, Measurement, PIDLoop, Plant, Transfer
from process_control.components import ComponentSchema
from process_control.controllers.derivative import DerivativeParams, DerivativeState
from process_control.controllers.derivative import step as derivative_step
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, track_output
from process_control.controllers.pi_controller import step as pi_step
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams, PIDLoopState
from process_control.flowsheet import FlowsheetReport, Port
from process_control.instrumentation import (
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.measurements import (
    ActuatorOutput,
    IndexReference,
    MeasurementReference,
    StateReference,
    StreamLocation,
    TotalSolidsReference,
    inlet_component_reference,
    inlet_flow_reference,
    input_signal_reference,
    outlet_component_reference,
    outlet_flow_reference,
    total_solids_reference,
)
from process_control.model import BoundModel, Params
from process_control.plants.activated_sludge import BSM1_LAYOUT, ActivatedSludgeInputs, activated_sludge_train, settled_state
from process_control.plants.bsm1_totalizer import BSM1Totalizer, BSM1TotalizerState
from process_control.streams import Stream
from process_control.units.layered_settler import SettlerParams, blanket_height, reactor_solids, settler_solids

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
    schema = BSM1_LAYOUT.biology.schema
    performance = BSM1Totalizer(schema, BSM1_LAYOUT.biology.composition_matrix(BSM1_LAYOUT.biology.kinetics_params), BSM1_LAYOUT.volumes)
    measurements = _measurements(selected, schema)
    handles = _handles(selected, schema, {name: measurement.unit for name, measurement in measurements.items()})
    temperature = Exogenous("temperature", "degC", 0.0, 35.0)
    train = activated_sludge_train(
        BSM1_LAYOUT,
        ActivatedSludgeInputs(
            kla=tuple(handles[f"kla_{index}"] for index in range(1, 6)),
            internal_recycle=handles["q_a"],
            return_sludge=handles["q_r"],
            underflow=Exogenous("q_underflow", "m3/h", 0.0, 1e6),
            temperature=temperature,
            temperature_k=Exogenous("temperature_k", "K", 273.15, 323.15),
        ),
    )
    totalizer = Equipment(
        "performance",
        performance,
        None,
        finite_only_policy(),
        {**handles, "influent_flow": Exogenous("influent_flow", "m3/h", 0.0, 1e6), "temperature": temperature},
    )
    signals = {name: _HANDLE_PORTS[next(other for other in HANDLES if handles[other] is handles[name])] for name in HANDLES}
    handle_measurements = tuple(
        Measurement(
            name,
            input_signal_reference(signals[name]) if isinstance(handles[name], Exogenous) else ActuatorOutput(signals[name]),
            handles[name].unit,
            0.0,
            1e12,
        )
        for name in HANDLES
    )
    component_high = tuple(10000.0 for _ in schema.names)
    plant = Plant(
        (*train.equipment, totalizer),
        (
            *train.transfers,
            Transfer(EquipmentPort("settler", "effluent"), EquipmentPort("performance", "effluent")),
            Transfer(EquipmentPort("sludge_split", "waste"), EquipmentPort("performance", "waste")),
        ),
        {
            "influent": Inlet(
                train.inlets["influent"],
                (0.0, 1e6),
                (tuple(0.0 for _ in component_high), component_high),
                (273.15, 323.15),
                (101325.0, 101325.0),
            )
        },
        {"effluent": EquipmentPort("performance", "out_effluent"), "waste": EquipmentPort("performance", "out_waste")},
        (*measurements.values(), *handle_measurements),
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

    return plant.bind((selected.control_interval_h, "h"), selected.substeps, initial_state, {}, selected.integrator)


_HANDLE_PORTS = {
    **{f"kla_{index}": f"reactor_{index}.kla" for index in range(1, 6)},
    "q_a": "recycle_split.internal_recycle",
    "q_r": "sludge_split.return_sludge",
    "q_w": "performance.q_w",
}


def _handles(config: BSM1Config, schema: ComponentSchema, measured: Mapping[str, str]) -> dict[str, EquipmentInput]:
    """Each handle's drive: a fixed exogenous drive, an open action, or a loop.

    Handles that name the same open action share its one lagged command.
    """
    handles: dict[str, EquipmentInput] = {}
    open_actions: dict[str, Action] = {}
    for index, name in enumerate(HANDLES):
        drive = config.drives[name]
        unit = "h-1" if name.startswith("kla_") else "m3/h"
        low, high = HANDLE_LIMITS[name]
        match drive:
            case Fixed():
                handles[name] = Exogenous(f"drive_{name}", unit, low, high)
            case Open(action=action):
                initial = OPEN_LOOP_HANDLES[index]
                handles[name] = open_actions.setdefault(
                    action, Action(action, unit, low, high, _handle_actuator(name, initial), jnp.asarray(initial))
                )
            case Loop():
                setpoint = None
                if isinstance(drive.setpoint, Open):
                    setpoint = Action(
                        drive.setpoint.action,
                        measured[drive.measurement],
                        0.0 if drive.setpoint.low is None else drive.setpoint.low,
                        100.0 if drive.setpoint.high is None else drive.setpoint.high,
                    )
                handles[name] = PIDLoop(
                    f"{name}_loop",
                    drive.measurement,
                    unit,
                    PIDLoopParams(
                        kp=jnp.asarray(drive.kp),
                        ki=jnp.asarray(drive.ki),
                        kd=jnp.asarray(0.0),
                        feedforward=jnp.asarray(drive.feedforward),
                        output_low=jnp.asarray(low),
                        output_high=jnp.asarray(high),
                        mode=jnp.asarray(0 if setpoint is None else 1, jnp.int32),
                        local_setpoint=jnp.asarray(drive.setpoint.value if isinstance(drive.setpoint, Fixed) else 0.0),
                    ),
                    _handle_actuator(name, drive.initial_output),
                    jnp.asarray(drive.initial_output),
                    setpoint,
                    BSM1PIDLoopInstrument(
                        modes=LoopModeCodes(remote=1, local=0),
                        initial_measurement=_initial_measurement(drive.measurement, schema),
                        initial_output=drive.initial_output,
                        tracking_time_h=drive.tracking_time_h,
                    ),
                )
    action_names = {item.name for item in handles.values() if isinstance(item, Action)}
    setpoint_names = [item.setpoint.name for item in handles.values() if isinstance(item, PIDLoop) and item.setpoint is not None]
    for name in setpoint_names:
        if name in action_names or setpoint_names.count(name) > 1:
            raise ValueError(f"duplicate BSM1 action name {name!r}")
    return handles


def _handle_actuator(name: str, initial_output: float) -> LaggedActuator | None:
    return LaggedActuator(initial_output, BSM1_KLA_ACTUATOR) if name.startswith("kla_") else None


def _measurements(config: BSM1Config, schema: ComponentSchema) -> dict[str, Measurement]:
    """BSM1's observations in their fixed noise order, before the handle readings."""
    loop_measurements = {drive.measurement for drive in config.drives.values() if isinstance(drive, Loop)}

    def analyzer(name: str, order: int, noise_period_h: float | None = None) -> tuple[ResponseAnalyzerInstrument, ResponseAnalyzerParams]:
        t90_h, low, high, noise = _OBSERVATION_SENSORS[name]
        instrument = ResponseAnalyzerInstrument(order=order) if noise_period_h is None else ResponseAnalyzerInstrument(order=order, noise_period_h=noise_period_h)
        params = ResponseAnalyzerParams(
            jnp.asarray(t90_h), jnp.asarray(low), jnp.asarray(high), jnp.asarray(noise if config.sensor_noise else 0.0), jnp.asarray(0.0)
        )
        return instrument, params

    def observed(name: str, unit: str, read: MeasurementReference) -> Measurement:
        if name not in _OBSERVATION_SENSORS:
            return Measurement(name, read, unit, 0.0, 1e12)
        order = 8 if name in {"s_nox_2", "s_nox_5", "s_nh_5", "effluent_s_nh", "influent_s_nh"} else 2
        if name in loop_measurements and name in {"s_nox_2", "oxygen_5"}:
            return Measurement(name, read, unit, 0.0, 1e12, *analyzer(name, order, config.control_interval_h))
        return Measurement(name, read, unit, 0.0, 1e12, *analyzer(name, order))

    def reactor(index: int, component: str) -> MeasurementReference:
        return IndexReference(StateReference(f"reactor_{index}", "g/m3"), schema.index(component))

    temperature_params = ResponseAnalyzerParams(
        jnp.asarray(1.0 / 60.0), jnp.asarray(5.0), jnp.asarray(35.0), jnp.asarray(0.5 if config.sensor_noise else 0.0), jnp.asarray(0.0)
    )
    measurements = [
        *(
            Measurement(f"reactor_{index}_state", StateReference(f"reactor_{index}", "g/m3"), "g/m3", 0.0, 1e12, shape=(len(schema.names),))
            for index in range(1, 6)
        ),
        observed("oxygen_3", "mg O2/L", reactor(3, "s_o")),
        observed("oxygen_4", "mg O2/L", reactor(4, "s_o")),
        observed("oxygen_5", "mg O2/L", reactor(5, "s_o")),
        observed("s_nox_2", "mg N/L", reactor(2, "s_no")),
        observed("s_nox_5", "mg N/L", reactor(5, "s_no")),
        observed("s_nh_5", "mg N/L", reactor(5, "s_nh")),
        observed("effluent_s_nh", "mg N/L", outlet_component_reference("effluent", schema.index("s_nh"))),
        observed("effluent_tss", "mg/L", total_solids_reference(StreamLocation.OUTLET, "effluent", schema)),
        observed("effluent_flow", "m3/h", outlet_flow_reference("effluent")),
        observed("influent_flow", "m3/h", inlet_flow_reference("influent")),
        observed("influent_s_nh", "mg N/L", inlet_component_reference("influent", schema.index("s_nh"))),
        observed("mlss", "mg/L", TotalSolidsReference(StateReference("reactor_5", "g/m3"), schema)),
        observed("underflow_tss", "mg/L", total_solids_reference(StreamLocation.FLOWSHEET_PORT, Port("settler", "underflow"), schema)),
        observed(
            "blanket_height",
            "m",
            BlanketHeightReference(TotalSolidsReference(StateReference("settler", "g/m3"), schema), BSM1_LAYOUT.settler, 1500.0, "m"),
        ),
        observed("solids_inventory_kg", "kg", BSM1SolidsInventoryReference(schema, BSM1_LAYOUT.volumes, BSM1_LAYOUT.settler, "kg")),
        _totalizer_measurement("temperature_h", schema),
        Measurement(
            "temperature",
            input_signal_reference("reactor_1.temperature"),
            "degC",
            0.0,
            1e12,
            ResponseAnalyzerInstrument(order=2, noise_period_h=config.control_interval_h),
            temperature_params,
        ),
        *(_totalizer_measurement(name, schema) for name in TOTALIZER_FIELDS if name != "temperature_h"),
    ]
    return {measurement.name: measurement for measurement in measurements}


def _initial_measurement(name: str, schema: ComponentSchema) -> float:
    if name == "s_nox_2":
        return OPEN_LOOP_REACTORS[1][schema.index("s_no")]
    if name == "oxygen_5":
        return OPEN_LOOP_REACTORS[4][schema.index("s_o")]
    raise ValueError(f"unsupported initial BSM1 loop measurement: {name!r}")


def _totalizer_measurement(name: str, schema: ComponentSchema) -> Measurement:
    units = {
        "effluent_flow_m3": "m3",
        "effluent_load_g": "g",
        "effluent_quality_kg": "kg",
        "aeration_kwh": "kWh",
        "pumping_kwh": "kWh",
        "mixing_kwh": "kWh",
        "waste_solids_kg": "kg",
        "limit_violation_h": "h",
        "kla_h": "dimensionless",
        "q_a_m3": "m3",
        "q_r_m3": "m3",
        "q_w_m3": "m3",
        "influent_flow_m3": "m3",
        "temperature_h": "°C·h",
    }
    shape = (len(schema.names),) if name == "effluent_load_g" else (5,) if name == "kla_h" else ()
    return Measurement(name, StateReference("performance", units[name], (name,)), units[name], 0.0, 1e12, shape=shape)


@dataclass(frozen=True)
class BlanketHeightReference:
    source: MeasurementReference
    settler: SettlerParams
    threshold: float
    unit: str

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        tss = self.source.resolve(plant, inlets, inputs, report)
        return blanket_height(tss, self.settler, self.threshold)


@dataclass(frozen=True)
class BSM1SolidsInventoryReference:
    schema: ComponentSchema
    volumes: tuple[float, ...]
    settler: SettlerParams
    unit: str

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        reactors = jnp.stack(tuple(_state_array(plant, f"reactor_{index}") for index in range(1, 6)))
        settler = _state_array(plant, "settler")
        return (reactor_solids(reactors, jnp.asarray(self.volumes), self.schema) + settler_solids(settler, self.settler, self.schema)) / 1000.0


def _state_array(plant: Mapping[str, object], name: str) -> jax.Array:
    state = plant[name]
    if not isinstance(state, jax.Array):
        raise TypeError(f"plant state {name!r} must be an array")
    return state
