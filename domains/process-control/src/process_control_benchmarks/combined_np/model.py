from collections.abc import Mapping

import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant, Transfer
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.fields import Phase, PortSpec, PrescribedContext
from process_control.flowsheet import Mixer, Splitter
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import KineticSource
from process_control.measurements import (
    ActuatorOutput,
    IndexReference,
    MeasurementReference,
    RatioReference,
    ScaleReference,
    StateReference,
    inlet_flow_reference,
    outlet_component_reference,
)
from process_control.model import BoundModel, Params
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
    temperature = Exogenous("temperature_k", "K", TEMPERATURE_K, TEMPERATURE_K)
    policy = finite_only_policy()

    def ramp(name: str, unit: str, high: float) -> Action:
        return Action(name, unit, 0.0, high, RampLimitedPump(), RampPumpParams(jnp.asarray(0.0), jnp.asarray(high), jnp.asarray(1e6)))

    equipment = (
        Equipment("anaerobic_mixer", Mixer(port, ("influent", "return_sludge"), context), None, policy, {"temperature_k": temperature}),
        Equipment("anaerobic", reactor, ReactiveCSTRParams(config.v_anaerobic), policy, {"temperature_k": temperature}),
        Equipment("anoxic_mixer", Mixer(port, ("anaerobic", "internal_recycle"), context), None, policy, {"temperature_k": temperature}),
        Equipment("anoxic", reactor, ReactiveCSTRParams(config.v_anoxic), policy, {"temperature_k": temperature}),
        Equipment(
            "aerobic",
            aerobic_reactor,
            ReactiveCSTRParams(config.v_aerobic),
            policy,
            {
                "kla": ramp("aeration", "h-1", config.kla_max),
                IRON_DOSE: ramp("iron_dose", "mg Fe/L", config.fe_dose_max),
                INFLUENT_FLOW: Exogenous("influent_flow", "m3/h", config.min_flow, config.max_flow),
                "temperature_k": temperature,
            },
        ),
        Equipment(
            "recycle_split",
            Splitter(port, ("internal_recycle",), "clarifier_feed"),
            None,
            policy,
            {"internal_recycle": ramp("recycle", "m3/h", config.q_recycle_max)},
        ),
        Equipment(
            "clarifier",
            IdealClarifier(ASM2D_SCHEMA, context),
            None,
            policy,
            {
                "q_ras": Exogenous(
                    Q_UNDERFLOW, "m3/h", 0.0, config.max_flow * (config.return_sludge_ratio + config.waste_sludge_ratio)
                ),
                "q_waste": Exogenous(Q_NO_CLARIFIER_WASTE, "m3/h", 0.0, 0.0),
                "temperature_k": temperature,
            },
        ),
        Equipment(
            "sludge_split",
            Splitter(port, ("return_sludge",), "waste"),
            None,
            policy,
            {"return_sludge": Exogenous(Q_RETURN, "m3/h", 0.0, config.max_flow * config.return_sludge_ratio)},
        ),
    )
    transfers = tuple(
        Transfer(EquipmentPort(*source), EquipmentPort(*target))
        for source, target in (
            (("anaerobic_mixer", "out"), ("anaerobic", "in")),
            (("anaerobic", "out"), ("anoxic_mixer", "anaerobic")),
            (("anoxic_mixer", "out"), ("anoxic", "in")),
            (("anoxic", "out"), ("aerobic", "in")),
            (("aerobic", "out"), ("recycle_split", "in")),
            (("recycle_split", "clarifier_feed"), ("clarifier", "feed")),
            (("recycle_split", "internal_recycle"), ("anoxic_mixer", "internal_recycle")),
            (("clarifier", "return_sludge"), ("sludge_split", "in")),
            (("sludge_split", "return_sludge"), ("anaerobic_mixer", "return_sludge")),
        )
    )
    sensor_high = {"po4": 10.0, "nh4": 35.0, "no3": 20.0, "anaerobic_po4": 30.0}

    def analyzer(name: str, unit: str, reference: MeasurementReference, noise: float) -> Measurement:
        params = ResponseAnalyzerParams(
            jnp.asarray(config.sensor_t90_h), jnp.asarray(0.0), jnp.asarray(sensor_high[name]), jnp.asarray(noise), jnp.asarray(0.0)
        )
        instrument = ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h)
        return Measurement(name, reference, unit, 0.0, sensor_high[name], instrument, params)

    measurements = (
        analyzer("po4", "mg P/L", _effluent_component("s_po4"), config.po4_noise_std),
        Measurement("po4_ideal", _effluent_component("s_po4"), "mg P/L", 0.0, sensor_high["po4"]),
        analyzer("nh4", "mg N/L", _effluent_component("s_nh"), config.nh4_noise_std),
        Measurement("nh4_ideal", _effluent_component("s_nh"), "mg N/L", 0.0, sensor_high["nh4"]),
        analyzer("no3", "mg N/L", _effluent_component("s_no"), config.no3_noise_std),
        Measurement("no3_ideal", _effluent_component("s_no"), "mg N/L", 0.0, sensor_high["no3"]),
        analyzer("anaerobic_po4", "mg P/L", _zone_component("anaerobic", "s_po4"), config.po4_noise_std),
        Measurement("aerobic_do", _zone_component("aerobic", "s_o"), "mg O2/L", 0.0, config.s_o_sat),
        Measurement("anoxic_do", _zone_component("anoxic", "s_o"), "mg O2/L", 0.0, config.s_o_sat),
        Measurement("anaerobic_x_bh", _zone_component("anaerobic", "x_bh"), "mg COD/L", 0.0, 10_000.0),
        Measurement("pha_pao_ratio", _zone_ratio("aerobic", "x_pha", "x_pao"), "dimensionless", 0.0, 2.0),
        Measurement("flow", inlet_flow_reference(), "m3/h", config.min_flow, config.max_flow),
        Measurement("iron_dose", ActuatorOutput(f"aerobic.{IRON_DOSE}"), "mg Fe/L", 0.0, config.fe_dose_max),
    )
    component_high = tuple(10_000.0 for _ in ASM2D_SCHEMA.names)
    influent = Inlet(
        EquipmentPort("anaerobic_mixer", "influent"),
        (config.min_flow, config.max_flow),
        (tuple(0.0 for _ in component_high), component_high),
        (TEMPERATURE_K, TEMPERATURE_K),
        (ATMOSPHERIC_PRESSURE_PA, ATMOSPHERIC_PRESSURE_PA),
    )
    plant = Plant(
        equipment,
        transfers,
        {"influent": influent},
        {
            "effluent": EquipmentPort("clarifier", "effluent"),
            "waste": EquipmentPort("sludge_split", "waste"),
            "clarifier_waste": EquipmentPort("clarifier", "waste_sludge"),
        },
        measurements,
    )

    initial = ASM2D_INFLUENT.at[4].set(2500.0).at[5].set(150.0)
    initial = initial.at[14].set(500.0).at[15].set(100.0).at[16].set(100.0)

    def initial_state(_params: Params, _inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        return {
            "anaerobic": initial.at[7].set(0.0),
            "anoxic": initial.at[7].set(0.0),
            "aerobic": initial.at[7].set(2.0),
        }

    return plant.bind((config.dt_h, "h"), 10, initial_state, {})


def _effluent_component(name: str):
    return outlet_component_reference("effluent", ASM2D_SCHEMA.index(name))


def _zone_component(zone: str, name: str):
    units = tuple(basis.unit for basis in ASM2D_SCHEMA.bases)
    return IndexReference(StateReference(zone, units), ASM2D_SCHEMA.index(name))


def _zone_ratio(zone: str, numerator: str, denominator: str):
    units = tuple(basis.unit for basis in ASM2D_SCHEMA.bases)
    return RatioReference(
        IndexReference(StateReference(zone, units), ASM2D_SCHEMA.index(numerator)),
        ScaleReference(IndexReference(StateReference(zone, units), ASM2D_SCHEMA.index(denominator)), 1.0, "mg COD/L", 1e-10),
    )
