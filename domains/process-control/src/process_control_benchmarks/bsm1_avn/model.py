from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, LaggedActuatorState
from process_control.actuators.lagged import reset as reset_lagged_actuator
from process_control.actuators.lagged import step as step_lagged_actuator
from process_control.components import ComponentSchema
from process_control.flowsheet import ContinuousInput, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    FlowsheetReport,
    InputSignalSpec,
    Instrumentation,
    LoopBinding,
    PassthroughInstrument,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
    actuator_output_signal,
)
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import CheckResult, check_result
from process_control.model import ActionSpec, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.plants.activated_sludge import activated_sludge_flowsheet, settled_state
from process_control.plants.bsm1_totalizer import BSM1Totalizer, BSM1TotalizerState
from process_control.streams import Stream
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA

from process_control_benchmarks.bsm1.config import Open
from process_control_benchmarks.bsm1.model import HANDLE_LIMITS, OPEN_LOOP_LAYER_TSS, BSM1PIDLoopInstrument
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.initial_state import BSM1AvNInitialState, avn_layout_with_carbon, seeded_reactors
from process_control_benchmarks.bsm1_avn.totalizer import AvNAccounting, AvNAccountingState, GasFluxCounter, GasFluxState

HANDLES = ("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w")
INITIAL_HANDLES = (0.0, 0.0, 10.0, 10.0, 3.5, 55338.0 / 24.0, 18446.0 / 24.0, 385.0 / 24.0)
type SensorRead = Callable[
    [Mapping[str, object], Mapping[str, object], Mapping[str, jax.Array], FlowsheetReport], jax.Array
]


@jax_dataclass
class KLAParams:
    initial_output: jax.Array
    active: jax.Array


@dataclass(frozen=True)
class BSM1AvNActuator:
    lagged: bool

    def reset(self, params: KLAParams):
        if self.lagged:
            return BSM1AvNActuatorState(reset_lagged_actuator(params.initial_output, BSM1_KLA_ACTUATOR).stages)
        return BSM1AvNActuatorState(params.initial_output[None])

    def apply(
        self, state: BSM1AvNActuatorState, command: jax.Array, params: KLAParams, dt: jax.Array
    ) -> tuple[BSM1AvNActuatorState, jax.Array]:
        if self.lagged:
            lagged = LaggedActuatorState(state.stages)
            next_state, output = step_lagged_actuator(
                lagged, jnp.where(params.active, command, 0.0), BSM1_KLA_ACTUATOR, dt
            )
            return BSM1AvNActuatorState(next_state.stages), output
        return BSM1AvNActuatorState(command[None]), command

    def commit(self, state: BSM1AvNActuatorState, realized: jax.Array, params: KLAParams) -> BSM1AvNActuatorState:
        del realized, params
        return state

    def output(self, state: BSM1AvNActuatorState) -> jax.Array:
        return state.stages[-1]

    def continuous_input(
        self,
        state_name: str,
        signal: str,
        state: BSM1AvNActuatorState,
        command: jax.Array,
        params: KLAParams,
    ) -> ContinuousInput[BSM1AvNActuatorState, KLAParams]:
        def no_checks(
            current: BSM1AvNActuatorState,
            _: Mapping[str, jax.Array],
            __: KLAParams,
            ___: Mapping[str, jax.Array],
        ) -> CheckResult:
            del current
            return check_result(())

        def derivative(
            current: BSM1AvNActuatorState,
            selected_command: jax.Array,
            actuator_params: KLAParams,
            _: Mapping[str, jax.Array],
        ) -> BSM1AvNActuatorState:
            target = jnp.clip(
                jnp.where(actuator_params.active, selected_command, 0.0),
                BSM1_KLA_ACTUATOR.low,
                BSM1_KLA_ACTUATOR.high,
            )
            previous_stages = jnp.concatenate((target[None], current.stages[:-1]))
            return BSM1AvNActuatorState((previous_stages - current.stages) / BSM1_KLA_ACTUATOR.time_constant)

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


@jax_dataclass
class BSM1AvNActuatorState:
    stages: jax.Array


def build_bsm1_avn_model(
    config: BSM1AvNConfig,
    initial_state: BSM1AvNInitialState | None = None,
):
    if not jax.config.jax_enable_x64:
        raise RuntimeError("BSM1-AvN requires float64 plant integration")
    layout = avn_layout_with_carbon(config.biology_params)
    schema = layout.biology.schema
    initial, layer_tss, settler_components = _initial_arrays(config, initial_state)
    base = activated_sludge_flowsheet(layout)
    performance = BSM1Totalizer(schema, layout.biology.composition_matrix(layout.biology.kinetics_params), layout.volumes)
    accounting = AvNAccounting(schema)
    gas_exchange, gas_params, channel_map = next(
        (exchange, params, channels)
        for exchange, params, channels in layout.additional_exchanges
        if exchange.gas == "N2O"
    )
    gas_index = schema.index(channel_map["N2O"])
    nodes = dict(base.nodes)
    connections: list[tuple[Port, Port]] = []
    for target, source in base.sources.items():
        if not isinstance(source, Port):
            continue
        if source.node.startswith("reactor_") and source.port == "out":
            index = int(source.node.removeprefix("reactor_"))
            source = Port(f"gas_counter_{index}", "out")
        connections.append((source, target))
    for index, (reactor, volume) in enumerate(zip(layout.reactors, layout.volumes, strict=True), start=1):
        nodes[f"gas_counter_{index}"] = Node(
            GasFluxCounter(schema, gas_exchange, gas_params, gas_index, volume),
            None,
            {"kla": f"kla_{index}", "temperature_k": "temperature_k"},
        )
        connections.append((Port(reactor, "out"), Port(f"gas_counter_{index}", "in")))
    nodes["performance"] = Node(performance, None, {name: name for name in performance.input_ports})
    nodes["avn_accounting"] = Node(
        accounting,
        None,
        {"carbon_flow": "carbon_flow", "influent_n_rate": "influent_n_rate"},
    )
    connections.extend(
        (
            (Port("settler", "effluent"), Port("performance", "effluent")),
            (Port("sludge_split", "waste"), Port("performance", "waste")),
            (Port("performance", "out_effluent"), Port("avn_accounting", "effluent")),
            (Port("performance", "out_waste"), Port("avn_accounting", "waste")),
        )
    )
    flowsheet = build_flowsheet(
        nodes,
        connections,
        base.external_inlets,
        {"effluent": Port("avn_accounting", "out_effluent"), "waste": Port("avn_accounting", "out_waste")},
    )

    sensors, instrument_params = _sensors(schema, config)
    actuators: dict[str, ActuatorBinding[BSM1AvNActuatorState, KLAParams]] = {
        **{
            name: ActuatorBinding(
                BSM1AvNActuator(True),
                name,
                f"{name}_actuator",
                (),
                "h-1",
                continuous=BSM1AvNActuator(True).continuous_input,
            )
            for name in ("kla_3", "kla_4", "kla_5")
        },
        "q_a": ActuatorBinding(BSM1AvNActuator(False), "q_a", "q_a_actuator", (), "m3/h"),
        "carbon_flow": ActuatorBinding(BSM1AvNActuator(False), "carbon_flow", "carbon_flow_actuator", (), "m3/h"),
    }
    if isinstance(config.wastage, Open):
        actuators["q_w"] = ActuatorBinding(BSM1AvNActuator(False), "q_w", "q_w_actuator", (), "m3/h")

    loops: dict[str, LoopBinding] = {}
    action_specs = [
        ActionSpec(f"do_setpoint_{index}", (), "mg O2/L", 0.3, 3.0, f"loop.kla_{index}")
        for index in (3, 4, 5)
    ]
    action_specs.append(ActionSpec("carbon_flow", (), "m3/h", 0.0, 5.0 / 24.0, "actuator.carbon_flow"))
    for index, (initial_output, actuator) in enumerate(zip((10.0, 10.0, 3.5), ("kla_3", "kla_4", "kla_5"), strict=True), start=3):
        loop_name = f"kla_{index}"
        loops[loop_name] = LoopBinding(
            BSM1PIDLoopInstrument(
                modes=_loop_modes(),
                initial_measurement=float(initial[-1, schema.index("s_o")]),
                initial_output=initial_output,
                tracking_time_h=0.001 * 24.0,
            ),
            "oxygen_5",
            actuator,
            f"do_setpoint_{index}",
            f"{loop_name}_loop",
            (),
            "mg O2/L",
        )
        instrument_params[f"{loop_name}_loop"] = _oxygen_params()
    loops["q_a"] = LoopBinding(
        BSM1PIDLoopInstrument(
            modes=_loop_modes(),
            initial_measurement=float(initial[1, schema.index("s_no2")] + initial[1, schema.index("s_no3")]),
            initial_output=55338.0 / 24.0,
            tracking_time_h=0.015 * 24.0,
        ),
        "s_nox_2_controller",
        "q_a",
        None,
        "q_a_loop",
        (),
        "mg N/L",
    )
    instrument_params["q_a_loop"] = _nitrate_params()
    instrument_params.update(
        {
            "kla_3_actuator": KLAParams(jnp.asarray(10.0), jnp.asarray(True)),
            "kla_4_actuator": KLAParams(jnp.asarray(10.0), jnp.asarray(True)),
            "kla_5_actuator": KLAParams(jnp.asarray(3.5), jnp.asarray(True)),
            "q_a_actuator": KLAParams(jnp.asarray(INITIAL_HANDLES[5]), jnp.asarray(True)),
            "carbon_flow_actuator": KLAParams(jnp.asarray(0.0), jnp.asarray(True)),
        }
    )
    if isinstance(config.wastage, Open):
        action_specs.append(
            ActionSpec("q_w", (), "m3/h", config.wastage.low or 0.0, config.wastage.high or HANDLE_LIMITS["q_w"][1], "actuator.q_w")
        )
        actuators["q_w"] = ActuatorBinding(BSM1AvNActuator(False), "q_w", "q_w_actuator", (), "m3/h")
        instrument_params["q_w_actuator"] = KLAParams(jnp.asarray(INITIAL_HANDLES[7]), jnp.asarray(True))
    signals = _signals()
    instrumentation: Instrumentation[SensorBinding, BSM1AvNActuatorState, KLAParams, object, object] = Instrumentation(
        sensors, actuators, loops, signals, instrument_params
    )
    fields = {
        "flow": FieldSpec((), "m3/h", 0.0, 1e6),
        "components": FieldSpec(
            (len(schema.names),),
            tuple(basis.unit for basis in schema.bases),
            tuple(0.0 for _ in schema.names),
            tuple(1e5 for _ in schema.names),
        ),
        "temperature_k": FieldSpec((), "K", 273.15, 323.15),
        "pressure_pa": FieldSpec((), "Pa", BSM1_PRESSURE_PA, BSM1_PRESSURE_PA),
    }
    carbon_fields = {
        **fields,
        "components": FieldSpec(
            (len(schema.names),),
            tuple(basis.unit for basis in schema.bases),
            tuple(0.0 for _ in schema.names),
            tuple(500_000.0 for _ in schema.names),
        ),
    }
    specs = Interface(
        exogenous=(
            ExogenousSpec("influent", "influent", fields=fields),
            ExogenousSpec("external_carbon", "external_carbon", fields=carbon_fields),
            ExogenousSpec("drive_kla_1", "kla_1", (), "h-1", 0.0, 15.0),
            ExogenousSpec("drive_kla_2", "kla_2", (), "h-1", 0.0, 15.0),
            ExogenousSpec("drive_q_r", "q_r", (), "m3/h", 0.0, HANDLE_LIMITS["q_r"][1]),
            *(() if isinstance(config.wastage, Open) else (ExogenousSpec("drive_q_w", "q_w", (), "m3/h", 0.0, HANDLE_LIMITS["q_w"][1]),)),
            ExogenousSpec("q_underflow", "q_underflow", (), "m3/h", 0.0, 1e6),
            ExogenousSpec("temperature", "temperature", (), "degC", 0.0, 35.0),
            ExogenousSpec("temperature_k", "temperature_k", (), "K", 273.15, 323.15),
            ExogenousSpec("influent_flow", "influent_flow", (), "m3/h", 0.0, 1e6),
            ExogenousSpec("influent_n_rate", "influent_n_rate", (), "kg/h", 0.0, 1e6),
        ),
        actions=tuple(action_specs),
        sensors=tuple(SensorSpec(name, binding.shape, binding.unit, 0.0, 1e12, name) for name, binding in sensors.items()),
    )

    def initial_plant(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del params, inlets
        totalizer = BSM1TotalizerState(
            jnp.asarray(0.0), jnp.zeros((len(schema.names),)), jnp.asarray(0.0), jnp.asarray(0.0),
            jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.zeros((5,)),
            jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0),
        )
        plant: dict[str, object] = dict(settled_state(layout, jnp.asarray(initial), jnp.asarray(layer_tss)))
        if settler_components is not None:
            plant["settler"] = jnp.asarray(settler_components)
        plant.update({f"gas_counter_{index}": GasFluxState(jnp.asarray(0.0)) for index in range(1, 6)})
        plant["performance"] = totalizer
        plant["avn_accounting"] = AvNAccountingState(jnp.asarray(0.0), jnp.asarray(0.0))
        return plant

    return bind(
        flowsheet,
        instrumentation,
        specs,
        1.0 / 60.0,
        config.substeps,
        initial_plant,
        {},
        integrator=config.integrator,
    )


def _initial_arrays(
    config: BSM1AvNConfig, initial_state: BSM1AvNInitialState | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    # NumPy keeps the build concrete when it runs inside a jitted batch.
    selected = initial_state or config.initial_state
    if selected is None:
        return (
            np.asarray(seeded_reactors(config.biology_params), np.float64),
            np.asarray(OPEN_LOOP_LAYER_TSS, np.float64),
            None,
        )
    return (
        np.asarray(selected.reactors, np.float64),
        np.asarray(selected.layer_tss, np.float64),
        np.asarray(selected.settler_components, np.float64),
    )


def _loop_modes():
    from process_control.controllers.loop_mode import LoopModeCodes

    return LoopModeCodes(remote=1, local=0, manual=(2,))


def _oxygen_params():
    from process_control.controllers.pid_instrument import PIDLoopParams

    return PIDLoopParams(
        kp=jnp.asarray(25.0 / 24.0),
        ki=jnp.asarray((25.0 / 24.0) / (0.002 * 24.0)),
        kd=jnp.asarray(0.0),
        feedforward=jnp.asarray(144.0 / 24.0),
        output_low=jnp.asarray(0.0),
        output_high=jnp.asarray(360.0 / 24.0),
        mode=jnp.asarray(1, jnp.int32),
        local_setpoint=jnp.asarray(2.0),
    )


def _nitrate_params():
    from process_control.controllers.pid_instrument import PIDLoopParams

    return PIDLoopParams(
        kp=jnp.asarray(10000.0 / 24.0),
        ki=jnp.asarray((10000.0 / 24.0) / (0.025 * 24.0)),
        kd=jnp.asarray(0.0),
        feedforward=jnp.asarray(18500.0 / 24.0),
        output_low=jnp.asarray(0.0),
        output_high=jnp.asarray(HANDLE_LIMITS["q_a"][1]),
        mode=jnp.asarray(0, jnp.int32),
        local_setpoint=jnp.asarray(1.0),
    )


def _signals() -> dict[str, InputSignalSpec]:
    values = {
        **{f"kla_{index}": InputSignalSpec((), "h-1") for index in range(1, 6)},
        "q_a": InputSignalSpec((), "m3/h"),
        "q_r": InputSignalSpec((), "m3/h"),
        "q_w": InputSignalSpec((), "m3/h"),
        "q_underflow": InputSignalSpec((), "m3/h"),
        "temperature": InputSignalSpec((), "degC"),
        "temperature_k": InputSignalSpec((), "K"),
        "influent_flow": InputSignalSpec((), "m3/h"),
        "influent_n_rate": InputSignalSpec((), "kg/h"),
        "carbon_flow": InputSignalSpec((), "m3/h"),
    }
    return values


def _sensors(schema: ComponentSchema, config: BSM1AvNConfig) -> tuple[dict[str, SensorBinding], dict[str, object]]:
    instrument_params: dict[str, object] = {}
    sensors: dict[str, SensorBinding] = {}

    def add(
        name: str,
        source: str,
        unit: str,
        read: SensorRead,
        analyzer: tuple[float, float, float, float] | None = None,
    ) -> None:
        if analyzer is None:
            binding = SensorBinding(PassthroughInstrument(), source, source, (), unit, read)
            instrument_params[source] = None
        else:
            t90, low, high, noise = analyzer
            binding = SensorBinding(
                ResponseAnalyzerInstrument(order=8 if t90 > 0.1 else 2, noise_period_h=1.0 / 60.0),
                source,
                source,
                (),
                unit,
                read,
            )
            instrument_params[source] = ResponseAnalyzerParams(
                jnp.asarray(t90), jnp.asarray(low), jnp.asarray(high),
                jnp.asarray(noise if config.sensor_noise else 0.0), jnp.asarray(0.0),
            )
        sensors[name] = binding

    def reactor(name: str, component: str) -> SensorRead:
        return lambda plant, _inlets, _inputs, _report: _plant_array(plant, name)[schema.index(component)]

    add("oxygen_5", "oxygen_5_sensor", "mg O2/L", reactor("reactor_5", "s_o"), (1.0 / 60.0, 0.0, 10.0, 0.25))
    add("s_no3_2", "s_no3_2_sensor", "mg N/L", reactor("reactor_2", "s_no3"))
    add(
        "s_nox_2_controller",
        "s_nox_2_controller_sensor",
        "mg N/L",
        lambda plant, _inlets, _inputs, _report: sum(
            (_plant_array(plant, "reactor_2")[schema.index(component)] for component in ("s_no2", "s_no3")),
            jnp.zeros(()),
        ),
        (10.0 / 60.0, 0.0, 20.0, 0.5),
    )
    add("s_nh4_5", "s_nh4_5_sensor", "mg N/L", reactor("reactor_5", "s_nh4"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add("s_no2_5", "s_no2_5_sensor", "mg N/L", reactor("reactor_5", "s_no2"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add("s_no3_5", "s_no3_5_sensor", "mg N/L", reactor("reactor_5", "s_no3"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add(
        "influent_flow", "influent_flow_sensor", "m3/h",
        lambda _plant, inlets, _inputs, _report: _inlet_stream(inlets).flow,
        (1.0 / 60.0, 0.0, 100000.0 / 24.0, 2500.0 / 24.0),
    )
    add(
        "influent_s_nh4", "influent_s_nh4_sensor", "mg N/L",
        lambda _plant, inlets, _inputs, _report: _inlet_stream(inlets).components[schema.index("s_nh4")],
        (1.0 / 6.0, 0.0, 50.0, 1.25),
    )
    add(
        "temperature", "temperature_sensor", "degC",
        lambda _plant, _inlets, inputs, _report: inputs["temperature"],
        (1.0 / 60.0, 5.0, 35.0, 0.5),
    )
    for name in HANDLES:
        signal = name
        if name in {"kla_3", "kla_4", "kla_5", "q_a"} or (name == "q_w" and isinstance(config.wastage, Open)):
            signal = actuator_output_signal(name)

        def read_handle(
            _plant: Mapping[str, object],
            _inlets: Mapping[str, object],
            inputs: Mapping[str, jax.Array],
            _report: FlowsheetReport,
            selected_signal: str = signal,
        ) -> jax.Array:
            return inputs[selected_signal]

        add(
            name,
            name,
            "h-1" if name.startswith("kla_") else "m3/h",
            read_handle,
        )
    add("carbon_flow", "carbon_flow", "m3/h", lambda _plant, _inlets, inputs, _report: inputs[actuator_output_signal("carbon_flow")])
    performance_readers: dict[str, tuple[str, Callable[[BSM1TotalizerState], jax.Array]]] = {
        "effluent_flow_m3": ("m3", lambda totalizer: totalizer.effluent_flow_m3),
        "effluent_load_g": ("g", lambda totalizer: totalizer.effluent_load_g),
        "effluent_quality_kg": ("kg", lambda totalizer: totalizer.effluent_quality_kg),
        "aeration_kwh": ("kWh", lambda totalizer: totalizer.aeration_kwh),
        "pumping_kwh": ("kWh", lambda totalizer: totalizer.pumping_kwh),
        "mixing_kwh": ("kWh", lambda totalizer: totalizer.mixing_kwh),
        "waste_solids_kg": ("kg", lambda totalizer: totalizer.waste_solids_kg),
        "limit_violation_h": ("h", lambda totalizer: totalizer.limit_violation_h),
        "kla_h": ("dimensionless", lambda totalizer: totalizer.kla_h),
        "q_a_m3": ("m3", lambda totalizer: totalizer.q_a_m3),
        "q_r_m3": ("m3", lambda totalizer: totalizer.q_r_m3),
        "q_w_m3": ("m3", lambda totalizer: totalizer.q_w_m3),
        "influent_flow_m3": ("m3", lambda totalizer: totalizer.influent_flow_m3),
        "temperature_h": ("°C·h", lambda totalizer: totalizer.temperature_h),
    }
    for field, (unit, read_totalizer) in performance_readers.items():
        add(
            field, field, unit,
            lambda plant, _inlets, _inputs, _report, reader=read_totalizer: reader(_totalizer_state(plant)),
        )
    add(
        "carbon_volume_m3", "carbon_volume_m3", "m3",
        lambda plant, _inlets, _inputs, _report: _accounting_state(plant).carbon_volume_m3,
    )
    add(
        "influent_n_kg", "influent_n_kg", "kg N",
        lambda plant, _inlets, _inputs, _report: _accounting_state(plant).influent_n_kg,
    )
    add(
        "stripped_n2o_n_kg", "stripped_n2o_n_kg", "kg N",
        lambda plant, _inlets, _inputs, _report: sum(
            (_gas_flux_state(plant, index).stripped_n2o_n_kg for index in range(1, 6)), jnp.zeros(())
        ),
    )
    return sensors, instrument_params


def _plant_array(plant: Mapping[str, object], name: str) -> jax.Array:
    value = plant[name]
    if not isinstance(value, jax.Array):
        raise TypeError(f"plant state {name!r} must be an array")
    return value


def _inlet_stream(inlets: Mapping[str, object]) -> Stream:
    value = inlets["influent"]
    if not isinstance(value, Stream):
        raise TypeError("influent inlet must be a Stream")
    return value


def _totalizer_state(plant: Mapping[str, object]) -> BSM1TotalizerState:
    value = plant["performance"]
    if not isinstance(value, BSM1TotalizerState):
        raise TypeError("performance node state has the wrong type")
    return value


def _accounting_state(plant: Mapping[str, object]) -> AvNAccountingState:
    value = plant["avn_accounting"]
    if not isinstance(value, AvNAccountingState):
        raise TypeError("AvN accounting node state has the wrong type")
    return value


def _gas_flux_state(plant: Mapping[str, object], index: int) -> GasFluxState:
    value = plant[f"gas_counter_{index}"]
    if not isinstance(value, GasFluxState):
        raise TypeError(f"gas counter state {index} has the wrong type")
    return value
