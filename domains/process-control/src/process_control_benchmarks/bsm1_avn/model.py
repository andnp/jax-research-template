from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, lag_chain_rates
from process_control.actuators.lagged import reset as reset_lagged_actuator
from process_control.authoring import Action, Equipment, EquipmentInput, EquipmentPort, Exogenous, Inlet, Measurement, PIDLoop, Plant, Transfer
from process_control.components import ComponentSchema
from process_control.flowsheet import ContinuousInput
from process_control.instrumentation import ResponseAnalyzerInstrument, ResponseAnalyzerParams
from process_control.integration_policy import IntegrationPolicy, finite_only_policy
from process_control.integration_records import CheckResult, check_result
from process_control.measurements import (
    ActuatorOutput,
    IndexReference,
    MeasurementReference,
    StateReference,
    SumReference,
    inlet_component_reference,
    inlet_flow_reference,
    input_signal_reference,
)
from process_control.model import Params
from process_control.plants.activated_sludge import ActivatedSludgeInputs, activated_sludge_train, settled_state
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
type SensorRead = MeasurementReference


@jax_dataclass
class KLAParams:
    initial_output: jax.Array
    active: jax.Array


@dataclass(frozen=True)
class LaggedKLA:
    """A kLa actuator whose output follows the command through the BSM1 lag chain, or relaxes to zero when inactive."""

    def reset(self, params: KLAParams) -> BSM1AvNActuatorState:
        return BSM1AvNActuatorState(reset_lagged_actuator(params.initial_output, BSM1_KLA_ACTUATOR).stages)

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
            return BSM1AvNActuatorState(lag_chain_rates(current.stages, target, BSM1_KLA_ACTUATOR))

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


@dataclass(frozen=True)
class HeldCommand:
    """An actuator that delivers each interval's command unchanged and starts at its initial output."""

    def reset(self, params: KLAParams) -> BSM1AvNActuatorState:
        return BSM1AvNActuatorState(params.initial_output[None])

    def apply(
        self, state: BSM1AvNActuatorState, command: jax.Array, params: KLAParams, dt: jax.Array
    ) -> tuple[BSM1AvNActuatorState, jax.Array]:
        del state, params, dt
        return BSM1AvNActuatorState(command[None]), command

    def commit(self, state: BSM1AvNActuatorState, realized: jax.Array, params: KLAParams) -> BSM1AvNActuatorState:
        del realized, params
        return state

    def output(self, state: BSM1AvNActuatorState) -> jax.Array:
        return state.stages[-1]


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
    performance = BSM1Totalizer(schema, layout.biology.composition_matrix(layout.biology.kinetics_params), layout.volumes)
    accounting = AvNAccounting(schema)
    gas_exchange, gas_params, channel_map = next(
        (exchange, params, channels)
        for exchange, params, channels in layout.additional_exchanges
        if exchange.gas == "N2O"
    )
    gas_index = schema.index(channel_map["N2O"])
    initial_oxygen = float(initial[-1, schema.index("s_o")])
    kla: dict[str, EquipmentInput] = {
        "kla_1": Exogenous("drive_kla_1", "h-1", 0.0, 15.0),
        "kla_2": Exogenous("drive_kla_2", "h-1", 0.0, 15.0),
        **{
            f"kla_{index}": PIDLoop(
                f"kla_{index}_loop",
                "oxygen_5",
                "h-1",
                _oxygen_params(),
                LaggedKLA(),
                KLAParams(jnp.asarray(initial_output), jnp.asarray(True)),
                Action(f"do_setpoint_{index}", "mg O2/L", 0.3, 3.0),
                BSM1PIDLoopInstrument(
                    modes=_loop_modes(),
                    initial_measurement=initial_oxygen,
                    initial_output=initial_output,
                    tracking_time_h=0.001 * 24.0,
                ),
            )
            for index, initial_output in ((3, 10.0), (4, 10.0), (5, 3.5))
        },
    }
    internal_recycle = PIDLoop(
        "q_a_loop",
        "s_nox_2_controller",
        "m3/h",
        _nitrate_params(),
        HeldCommand(),
        KLAParams(jnp.asarray(INITIAL_HANDLES[5]), jnp.asarray(True)),
        None,
        BSM1PIDLoopInstrument(
            modes=_loop_modes(),
            initial_measurement=float(initial[1, schema.index("s_no2")] + initial[1, schema.index("s_no3")]),
            initial_output=55338.0 / 24.0,
            tracking_time_h=0.015 * 24.0,
        ),
    )
    return_sludge = Exogenous("drive_q_r", "m3/h", 0.0, HANDLE_LIMITS["q_r"][1])
    wastage: EquipmentInput = (
        Action(
            "q_w",
            "m3/h",
            config.wastage.low or 0.0,
            config.wastage.high or HANDLE_LIMITS["q_w"][1],
            HeldCommand(),
            KLAParams(jnp.asarray(INITIAL_HANDLES[7]), jnp.asarray(True)),
        )
        if isinstance(config.wastage, Open)
        else Exogenous("drive_q_w", "m3/h", 0.0, HANDLE_LIMITS["q_w"][1])
    )
    temperature = Exogenous("temperature", "degC", 0.0, 35.0)
    temperature_k = Exogenous("temperature_k", "K", 273.15, 323.15)
    train = activated_sludge_train(
        layout,
        ActivatedSludgeInputs(
            kla=tuple(kla.values()),
            internal_recycle=internal_recycle,
            return_sludge=return_sludge,
            underflow=Exogenous("q_underflow", "m3/h", 0.0, 1e6),
            temperature=temperature,
            temperature_k=temperature_k,
        ),
    )
    reactor_outlets = {EquipmentPort(reactor, "out"): EquipmentPort(f"gas_counter_{index}", "out") for index, reactor in enumerate(layout.reactors, start=1)}
    transfers = [Transfer(reactor_outlets.get(transfer.source, transfer.source), transfer.target) for transfer in train.transfers]
    gas_counters = []
    for index, (reactor, volume) in enumerate(zip(layout.reactors, layout.volumes, strict=True), start=1):
        gas_counters.append(
            Equipment(
                f"gas_counter_{index}",
                GasFluxCounter(schema, gas_exchange, gas_params, gas_index, volume),
                None,
                finite_only_policy(),
                {"kla": kla[f"kla_{index}"], "temperature_k": temperature_k},
            )
        )
        transfers.append(Transfer(EquipmentPort(reactor, "out"), EquipmentPort(f"gas_counter_{index}", "in")))
    totalizer = Equipment(
        "performance",
        performance,
        None,
        finite_only_policy(),
        {
            **kla,
            "q_a": internal_recycle,
            "q_r": return_sludge,
            "q_w": wastage,
            "influent_flow": Exogenous("influent_flow", "m3/h", 0.0, 1e6),
            "temperature": temperature,
        },
    )
    carbon_flow = Action(
        "carbon_flow", "m3/h", 0.0, 5.0 / 24.0, HeldCommand(), KLAParams(jnp.asarray(0.0), jnp.asarray(True))
    )
    avn_accounting = Equipment(
        "avn_accounting",
        accounting,
        None,
        finite_only_policy(),
        {"carbon_flow": carbon_flow, "influent_n_rate": Exogenous("influent_n_rate", "kg N/h", 0.0, 1e6)},
    )
    transfers.extend(
        (
            Transfer(EquipmentPort("settler", "effluent"), EquipmentPort("performance", "effluent")),
            Transfer(EquipmentPort("sludge_split", "waste"), EquipmentPort("performance", "waste")),
            Transfer(EquipmentPort("performance", "out_effluent"), EquipmentPort("avn_accounting", "effluent")),
            Transfer(EquipmentPort("performance", "out_waste"), EquipmentPort("avn_accounting", "waste")),
        )
    )
    handles = {
        **kla,
        "q_a": internal_recycle,
        "q_r": return_sludge,
        "q_w": wastage,
    }
    handle_signals = {
        **{name: f"reactor_{index}.kla" for index, name in enumerate(kla, start=1)},
        "q_a": "recycle_split.internal_recycle",
        "q_r": "sludge_split.return_sludge",
        "q_w": "performance.q_w",
    }

    def stream(high: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return tuple(0.0 for _ in schema.names), tuple(high for _ in schema.names)

    plant = Plant(
        (*train.equipment, *gas_counters, totalizer, avn_accounting),
        tuple(transfers),
        {
            "influent": Inlet(train.inlets["influent"], (0.0, 1e6), stream(1e5), (273.15, 323.15), (BSM1_PRESSURE_PA, BSM1_PRESSURE_PA)),
            "external_carbon": Inlet(
                train.inlets["external_carbon"], (0.0, 1e6), stream(500_000.0), (273.15, 323.15), (BSM1_PRESSURE_PA, BSM1_PRESSURE_PA)
            ),
        },
        {"effluent": EquipmentPort("avn_accounting", "out_effluent"), "waste": EquipmentPort("avn_accounting", "out_waste")},
        _measurements(schema, config, handles, handle_signals),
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

    return plant.bind((1.0 / 60.0, "h"), config.substeps, initial_plant, {}, config.integrator)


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


def _measurements(
    schema: ComponentSchema,
    config: BSM1AvNConfig,
    handles: Mapping[str, EquipmentInput],
    handle_signals: Mapping[str, str],
) -> tuple[Measurement, ...]:
    """BSM1-AvN's readings in their fixed noise order; actuated handles read their actuator output."""
    measurements: list[Measurement] = []

    def add(name: str, unit: str, read: SensorRead, analyzer: tuple[float, float, float, float] | None = None) -> None:
        if analyzer is None:
            measurements.append(Measurement(name, read, unit, 0.0, 1e12))
            return
        t90, low, high, noise = analyzer
        params = ResponseAnalyzerParams(
            jnp.asarray(t90), jnp.asarray(low), jnp.asarray(high), jnp.asarray(noise if config.sensor_noise else 0.0), jnp.asarray(0.0)
        )
        instrument = ResponseAnalyzerInstrument(order=8 if t90 > 0.1 else 2, noise_period_h=1.0 / 60.0)
        measurements.append(Measurement(name, read, unit, 0.0, 1e12, instrument, params))

    def reactor(name: str, component: str) -> SensorRead:
        return IndexReference(StateReference(name, "g/m3"), schema.index(component))

    add("oxygen_5", "mg O2/L", reactor("reactor_5", "s_o"), (1.0 / 60.0, 0.0, 10.0, 0.25))
    add("s_no3_2", "mg N/L", reactor("reactor_2", "s_no3"))
    add(
        "s_nox_2_controller",
        "mg N/L",
        SumReference(tuple(IndexReference(StateReference("reactor_2", "g/m3"), schema.index(component)) for component in ("s_no2", "s_no3"))),
        (10.0 / 60.0, 0.0, 20.0, 0.5),
    )
    add("s_nh4_5", "mg N/L", reactor("reactor_5", "s_nh4"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add("s_no2_5", "mg N/L", reactor("reactor_5", "s_no2"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add("s_no3_5", "mg N/L", reactor("reactor_5", "s_no3"), (1.0 / 6.0, 0.0, 20.0, 0.5))
    add("influent_flow", "m3/h", inlet_flow_reference("influent"), (1.0 / 60.0, 0.0, 100000.0 / 24.0, 2500.0 / 24.0))
    add(
        "influent_s_nh4",
        "mg N/L",
        inlet_component_reference("influent", schema.index("s_nh4")),
        (1.0 / 6.0, 0.0, 50.0, 1.25),
    )
    add("temperature", "degC", input_signal_reference("reactor_1.temperature"), (1.0 / 60.0, 5.0, 35.0, 0.5))
    for name in HANDLES:
        signal = handle_signals[name]
        read = input_signal_reference(signal) if isinstance(handles[name], Exogenous) else ActuatorOutput(signal)
        add(name, "h-1" if name.startswith("kla_") else "m3/h", read)
    add("carbon_flow", "m3/h", ActuatorOutput("avn_accounting.carbon_flow"))
    performance_units = {
        "effluent_flow_m3": "m3", "effluent_load_g": "g", "effluent_quality_kg": "kg",
        "aeration_kwh": "kWh", "pumping_kwh": "kWh", "mixing_kwh": "kWh", "waste_solids_kg": "kg",
        "limit_violation_h": "h", "kla_h": "dimensionless", "q_a_m3": "m3", "q_r_m3": "m3",
        "q_w_m3": "m3", "influent_flow_m3": "m3", "temperature_h": "°C·h",
    }
    for field, unit in performance_units.items():
        add(field, unit, StateReference("performance", unit, (field,)))
    add("carbon_volume_m3", "m3", StateReference("avn_accounting", "m3", ("carbon_volume_m3",)))
    add("influent_n_kg", "kg N", StateReference("avn_accounting", "kg N", ("influent_n_kg",)))
    add(
        "stripped_n2o_n_kg",
        "kg N",
        SumReference(tuple(StateReference(f"gas_counter_{index}", "kg N", ("stripped_n2o_n_kg",)) for index in range(1, 6))),
    )
    return tuple(measurements)
