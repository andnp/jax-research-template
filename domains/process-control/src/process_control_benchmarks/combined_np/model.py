from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.fields import Phase, PortSpec, PrescribedContext
from process_control.flowsheet import FlowsheetReport, Mixer, Node, Port, Splitter, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    PassthroughInstrument,
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
    actuator_output_signal,
    inlet_flow_read,
    input_signal_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import KineticSource
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.streams import Stream
from process_control.units.asm2d_kinetics import ASM2D_SCHEMA, ASM2dKinetics
from process_control.units.bsm1_oxygen import BSM1_PRESSURE_PA
from process_control.units.exchange import OXYGEN_BASIS, DissolvedGasExchange, DissolvedGasExchangeParams, ExchangeSource
from process_control.units.ideal_clarifier import IdealClarifier
from process_control.units.iron_phosphate import INFLUENT_FLOW, IRON_DOSE, IronPhosphateSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative
from process_control_benchmarks.combined_np.config import CombinedNPConfig

ATMOSPHERIC_PRESSURE_PA = BSM1_PRESSURE_PA
TEMPERATURE_K = 288.15
KLA_AEROBIC = "kla_aerobic"
Q_RECYCLE = "q_recycle"
Q_UNDERFLOW = "q_underflow"
Q_RETURN = "q_return"
Q_NO_CLARIFIER_WASTE = "q_no_clarifier_waste"


def build_combined_np_model(config: CombinedNPConfig) -> BoundModel:
    context = PrescribedContext(pressure_pa=ATMOSPHERIC_PRESSURE_PA)
    port = PortSpec(ASM2D_SCHEMA, Phase.LIQUID)
    kinetics = KineticSource.bind(ASM2dKinetics(), config.asm2d, ASM2D_SCHEMA)
    oxygen = ExchangeSource.bind(
        DissolvedGasExchange("O2", OXYGEN_BASIS, lambda _temperature: jnp.asarray(config.s_o_sat)),
        DissolvedGasExchangeParams(kla_theta=1.0),
        ASM2D_SCHEMA,
        {"O2": "s_o"},
    )
    iron_phosphate = IronPhosphateSource.bind(
        ASM2D_SCHEMA, config.precipitation, precipitation_time_h=config.dt_h
    )
    reactor = ReactiveCSTR(ASM2D_SCHEMA, (kinetics,), temperature_input=False, projection=nonnegative, context=context)
    aerobic_reactor = ReactiveCSTR(
        ASM2D_SCHEMA, (kinetics, oxygen, iron_phosphate), temperature_input=False, projection=nonnegative, context=context
    )
    nodes = {
        "anaerobic_mixer": Node(
            Mixer(port, ("influent", "return_sludge"), context), None, {"temperature_k": "temperature_k"},
            policy=finite_only_policy()
        ),
        "anaerobic": Node(reactor, ReactiveCSTRParams(config.v_anaerobic), {"temperature_k": "temperature_k"}, policy=finite_only_policy()),
        "anoxic_mixer": Node(
            Mixer(port, ("anaerobic", "internal_recycle"), context), None, {"temperature_k": "temperature_k"},
            policy=finite_only_policy()
        ),
        "anoxic": Node(reactor, ReactiveCSTRParams(config.v_anoxic), {"temperature_k": "temperature_k"}, policy=finite_only_policy()),
        "aerobic": Node(
            aerobic_reactor,
            ReactiveCSTRParams(config.v_aerobic),
            {
                "kla": KLA_AEROBIC,
                IRON_DOSE: "iron_dose",
                INFLUENT_FLOW: INFLUENT_FLOW,
                "temperature_k": "temperature_k",
            },
            policy=finite_only_policy(),
        ),
        "recycle_split": Node(
            Splitter(port, ("internal_recycle",), "clarifier_feed"), None, {"internal_recycle": Q_RECYCLE},
            policy=finite_only_policy()
        ),
        "clarifier": Node(
            IdealClarifier(ASM2D_SCHEMA, context),
            None,
            {"q_ras": Q_UNDERFLOW, "q_waste": Q_NO_CLARIFIER_WASTE, "temperature_k": "temperature_k"},
            policy=finite_only_policy(),
        ),
        "sludge_split": Node(
            Splitter(port, ("return_sludge",), "waste"), None, {"return_sludge": Q_RETURN},
            policy=finite_only_policy()
        ),
    }
    connections = (
        (Port("anaerobic_mixer", "out"), Port("anaerobic", "in")),
        (Port("anaerobic", "out"), Port("anoxic_mixer", "anaerobic")),
        (Port("anoxic_mixer", "out"), Port("anoxic", "in")),
        (Port("anoxic", "out"), Port("aerobic", "in")),
        (Port("aerobic", "out"), Port("recycle_split", "in")),
        (Port("recycle_split", "clarifier_feed"), Port("clarifier", "feed")),
        (Port("recycle_split", "internal_recycle"), Port("anoxic_mixer", "internal_recycle")),
        (Port("clarifier", "return_sludge"), Port("sludge_split", "in")),
        (Port("sludge_split", "return_sludge"), Port("anaerobic_mixer", "return_sludge")),
    )
    flowsheet = build_flowsheet(
        nodes,
        connections,
        {"influent": Port("anaerobic_mixer", "influent")},
        {
            "effluent": Port("clarifier", "effluent"),
            "waste": Port("sludge_split", "waste"),
            "clarifier_waste": Port("clarifier", "waste_sludge"),
        },
    )

    sensor_high = {"po4": 10.0, "nh4": 35.0, "no3": 20.0, "anaerobic_po4": 30.0}
    analyzers = {
        f"{name}_analyzer": ResponseAnalyzerParams(
            jnp.asarray(config.sensor_t90_h),
            jnp.asarray(0.0),
            jnp.asarray(sensor_high[name]),
            jnp.asarray(noise),
            jnp.asarray(0.0),
        )
        for name, noise in {
            "po4": config.po4_noise_std,
            "nh4": config.nh4_noise_std,
            "no3": config.no3_noise_std,
            "anaerobic_po4": config.po4_noise_std,
        }.items()
    }
    sensors = {
        "po4": SensorBinding(
            ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
            "effluent.s_po4",
            "po4_analyzer",
            (),
            "mg P/L",
            _effluent_component("s_po4"),
        ),
        "po4_ideal": SensorBinding(
            PassthroughInstrument(), "effluent.s_po4", "po4_ideal", (), "mg P/L", _effluent_component("s_po4")
        ),
        "nh4": SensorBinding(
            ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
            "effluent.s_nh",
            "nh4_analyzer",
            (),
            "mg N/L",
            _effluent_component("s_nh"),
        ),
        "nh4_ideal": SensorBinding(
            PassthroughInstrument(), "effluent.s_nh", "nh4_ideal", (), "mg N/L", _effluent_component("s_nh")
        ),
        "no3": SensorBinding(
            ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
            "effluent.s_no",
            "no3_analyzer",
            (),
            "mg N/L",
            _effluent_component("s_no"),
        ),
        "no3_ideal": SensorBinding(
            PassthroughInstrument(), "effluent.s_no", "no3_ideal", (), "mg N/L", _effluent_component("s_no")
        ),
        "anaerobic_po4": SensorBinding(
            ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
            "anaerobic.s_po4",
            "anaerobic_po4_analyzer",
            (),
            "mg P/L",
            _zone_component("anaerobic", "s_po4"),
        ),
        "aerobic_do": SensorBinding(
            PassthroughInstrument(), "aerobic.s_o", "aerobic_do", (), "mg O2/L", _zone_component("aerobic", "s_o")
        ),
        "anoxic_do": SensorBinding(
            PassthroughInstrument(), "anoxic.s_o", "anoxic_do", (), "mg O2/L", _zone_component("anoxic", "s_o")
        ),
        "anaerobic_x_bh": SensorBinding(
            PassthroughInstrument(),
            "anaerobic.x_bh",
            "anaerobic_x_bh",
            (),
            "mg COD/L",
            _zone_component("anaerobic", "x_bh"),
        ),
        "pha_pao_ratio": SensorBinding(
            PassthroughInstrument(),
            "aerobic.pha_pao_ratio",
            "pha_pao_ratio",
            (),
            "dimensionless",
            _zone_ratio("aerobic", "x_pha", "x_pao"),
        ),
        "flow": SensorBinding(PassthroughInstrument(), "influent.flow", "flow", (), "m3/h", inlet_flow_read()),
        "iron_dose": SensorBinding(
            PassthroughInstrument(),
            actuator_output_signal("iron"),
            "iron_dose_sensor",
            (),
            "mg Fe/L",
            input_signal_read(actuator_output_signal("iron")),
        ),
    }
    actuator_params = {
        "aeration_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.kla_max), jnp.asarray(1e6)),
        "recycle_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.q_recycle_max), jnp.asarray(1e6)),
        "iron_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.fe_dose_max), jnp.asarray(1e6)),
    }
    aeration_pump = RampLimitedPump()
    recycle_pump = RampLimitedPump()
    iron_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors=sensors,
        actuators={
            "aeration": ActuatorBinding(
                aeration_pump,
                KLA_AEROBIC,
                "aeration_pump",
                (),
                "h-1",
                continuous=aeration_pump.continuous_input,
            ),
            "recycle": ActuatorBinding(
                recycle_pump,
                Q_RECYCLE,
                "recycle_pump",
                (),
                "m3/h",
                continuous=recycle_pump.continuous_input,
            ),
            "iron": ActuatorBinding(
                iron_pump,
                "iron_dose",
                "iron_pump",
                (),
                "mg Fe/L",
                continuous=iron_pump.continuous_input,
            ),
        },
        loops={},
        signals={
            KLA_AEROBIC: InputSignalSpec((), "h-1"),
            Q_RECYCLE: InputSignalSpec((), "m3/h"),
            Q_UNDERFLOW: InputSignalSpec((), "m3/h"),
            Q_RETURN: InputSignalSpec((), "m3/h"),
            Q_NO_CLARIFIER_WASTE: InputSignalSpec((), "m3/h"),
            INFLUENT_FLOW: InputSignalSpec((), "m3/h"),
            "iron_dose": InputSignalSpec((), "mg Fe/L"),
            "temperature_k": InputSignalSpec((), "K"),
        },
        default_params={
            **analyzers,
            "po4_ideal": None,
            "nh4_ideal": None,
            "no3_ideal": None,
            "aerobic_do": None,
            "anoxic_do": None,
            "anaerobic_x_bh": None,
            "pha_pao_ratio": None,
            "flow": None,
            "iron_dose_sensor": None,
            **actuator_params,
        },
    )
    component_high = tuple(10_000.0 for _ in ASM2D_SCHEMA.names)
    influent_fields = {
        "flow": FieldSpec((), "m3/h", config.min_flow, config.max_flow),
        "components": FieldSpec((len(ASM2D_SCHEMA.names),), tuple(basis.unit for basis in ASM2D_SCHEMA.bases), tuple(0.0 for _ in component_high), component_high),
        "temperature_k": FieldSpec((), "K", TEMPERATURE_K, TEMPERATURE_K),
        "pressure_pa": FieldSpec((), "Pa", ATMOSPHERIC_PRESSURE_PA, ATMOSPHERIC_PRESSURE_PA),
    }
    specs = Interface(
        actions=(
            ActionSpec("aeration", (), "h-1", 0.0, config.kla_max, "actuator.aeration"),
            ActionSpec("recycle", (), "m3/h", 0.0, config.q_recycle_max, "actuator.recycle"),
            ActionSpec("iron_dose", (), "mg Fe/L", 0.0, config.fe_dose_max, "actuator.iron"),
        ),
        exogenous=(
            ExogenousSpec("influent", "influent", fields=influent_fields),
            ExogenousSpec("influent_flow", INFLUENT_FLOW, (), "m3/h", config.min_flow, config.max_flow),
            ExogenousSpec(
                "q_underflow",
                Q_UNDERFLOW,
                (),
                "m3/h",
                0.0,
                config.max_flow * (config.return_sludge_ratio + config.waste_sludge_ratio),
            ),
            ExogenousSpec("q_return", Q_RETURN, (), "m3/h", 0.0, config.max_flow * config.return_sludge_ratio),
            ExogenousSpec("q_no_clarifier_waste", Q_NO_CLARIFIER_WASTE, (), "m3/h", 0.0, 0.0),
            ExogenousSpec("temperature_k", "temperature_k", (), "K", TEMPERATURE_K, TEMPERATURE_K),
        ),
        sensors=(
            SensorSpec("po4", (), "mg P/L", 0.0, sensor_high["po4"], "po4"),
            SensorSpec("po4_ideal", (), "mg P/L", 0.0, sensor_high["po4"], "po4_ideal"),
            SensorSpec("nh4", (), "mg N/L", 0.0, sensor_high["nh4"], "nh4"),
            SensorSpec("nh4_ideal", (), "mg N/L", 0.0, sensor_high["nh4"], "nh4_ideal"),
            SensorSpec("no3", (), "mg N/L", 0.0, sensor_high["no3"], "no3"),
            SensorSpec("no3_ideal", (), "mg N/L", 0.0, sensor_high["no3"], "no3_ideal"),
            SensorSpec("anaerobic_po4", (), "mg P/L", 0.0, sensor_high["anaerobic_po4"], "anaerobic_po4"),
            SensorSpec("aerobic_do", (), "mg O2/L", 0.0, config.s_o_sat, "aerobic_do"),
            SensorSpec("anoxic_do", (), "mg O2/L", 0.0, config.s_o_sat, "anoxic_do"),
            SensorSpec("anaerobic_x_bh", (), "mg COD/L", 0.0, 10_000.0, "anaerobic_x_bh"),
            SensorSpec("pha_pao_ratio", (), "dimensionless", 0.0, 2.0, "pha_pao_ratio"),
            SensorSpec("flow", (), "m3/h", config.min_flow, config.max_flow, "flow"),
            SensorSpec("iron_dose", (), "mg Fe/L", 0.0, config.fe_dose_max, "iron_dose"),
        ),
    )

    initial = ASM2D_INFLUENT.at[4].set(2500.0).at[5].set(150.0)
    initial = initial.at[14].set(500.0).at[15].set(100.0).at[16].set(100.0)

    def initial_state(_params: Params, _inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        return {
            "anaerobic": initial.at[7].set(0.0),
            "anoxic": initial.at[7].set(0.0),
            "aerobic": initial.at[7].set(2.0),
        }

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt_h,
        substeps=10,
        initial_state=initial_state,
        initial_modes={},
    )


def _effluent_component(name: str):
    index = ASM2D_SCHEMA.index(name)

    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["effluent"].components[index]

    return read


def _zone_component(zone: str, name: str):
    index = ASM2D_SCHEMA.index(name)

    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        state = plant[zone]
        if not isinstance(state, jax.Array):
            raise TypeError(f"{zone} state must be an array")
        return state[index]

    return read


def _zone_ratio(zone: str, numerator: str, denominator: str):
    numerator_index = ASM2D_SCHEMA.index(numerator)
    denominator_index = ASM2D_SCHEMA.index(denominator)

    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, inputs, report
        state = plant[zone]
        if not isinstance(state, jax.Array):
            raise TypeError(f"{zone} state must be an array")
        return state[numerator_index] / (state[denominator_index] + 1e-10)

    return read
