from collections.abc import Mapping

import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant, Transfer
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import ConstantContext, Phase, PortSpec, PrescribedContext
from process_control.flowsheet import Mixer, Port
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    draw_shortfall_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.inventory import IdentityChart
from process_control.kinetics import ZERO_CELSIUS
from process_control.ledger import LedgerSpec
from process_control.measurements import (
    IntervalIntegral,
    StateReference,
    inlet_flow_reference,
    outlet_component_reference,
    outlet_flow_reference,
    port_flow_reference,
)
from process_control.model import BoundModel, Params
from process_control.streams import Stream
from process_control.units.holdup import DRAW_INTERLOCK, HoldupParams, OverflowLaw, VariableHoldup, holdup_policy
from process_control.units.monod_uptake import MonodUptakeSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative

from process_control_benchmarks.reject_water.config import RejectWaterConfig

NITRIFICATION_MAX_RATE = "nitrification_max_rate_mg_n_per_l_h"
AMMONIA_HALF_SATURATION = "ammonia_half_saturation_mg_n_per_l"
# Benchmark-local assumption; the value matches the chlorine benchmark's influent but is not shared with it.
TEMPERATURE_K = 20.0 + ZERO_CELSIUS
PRESSURE_PA = 101_325.0
RETURN_DRAW = "return"
RETURN_FLOW_SIGNAL = "reject_tank.q_return"


def reject_water_schema() -> ComponentSchema:
    return ComponentSchema(
        names=("ammonia_n",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("mg N/L", Quantity.PROXY, "N"),),
    )


def build_reject_water_model(config: RejectWaterConfig) -> BoundModel:
    schema = reject_water_schema()
    liquid = PortSpec(schema, Phase.LIQUID)
    context = PrescribedContext(pressure_pa=PRESSURE_PA)
    tank = VariableHoldup(
        schema,
        inlets=("production",),
        draws=(RETURN_DRAW,),
        overflow="overflow",
        chart=IdentityChart(),
        overflow_law=OverflowLaw.CAPACITY,
        context=context,
    )
    plant = ReactiveCSTR(
        schema,
        (MonodUptakeSource(schema, "ammonia_n", NITRIFICATION_MAX_RATE, AMMONIA_HALF_SATURATION),),
        temperature_input=False,
        projection=nonnegative,
        context=ConstantContext(TEMPERATURE_K, PRESSURE_PA),
    )
    temperature = Exogenous("temperature", "K", TEMPERATURE_K, TEMPERATURE_K)
    pump = RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.q_reject_max), jnp.asarray(config.reject_pump_max_ramp_rate))
    equipment = (
        Equipment(
            "reject_tank",
            tank,
            HoldupParams(v_min_m3=jnp.asarray(config.reject_tank_min_m3), capacity_m3=jnp.asarray(config.reject_tank_max)),
            holdup_policy(tank),
            {
                "temperature_k": temperature,
                f"q_{RETURN_DRAW}": Action("reject_flow", "m3/h", 0.0, config.q_reject_max, RampLimitedPump(), pump),
            },
        ),
        Equipment("mixer", Mixer(liquid, ("main", "reject"), context), None, finite_only_policy(), {"temperature_k": temperature}),
        Equipment(
            "plant",
            plant,
            ReactiveCSTRParams(
                volume=config.plant_volume,
                source_params={
                    NITRIFICATION_MAX_RATE: jnp.asarray(config.nitrification_rate),
                    AMMONIA_HALF_SATURATION: jnp.asarray(config.k_nh),
                },
            ),
            finite_only_policy(),
        ),
    )
    nh4_high = config.nh4_range_high
    main_flow_high = config.max_flow
    analyzer = ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.nh4_sample_interval_h)
    analyzer_params = ResponseAnalyzerParams(
        jnp.asarray(config.nh4_t90_h), jnp.asarray(0.0), jnp.asarray(nh4_high), jnp.asarray(config.nh4_noise_std), jnp.asarray(0.0)
    )
    effluent_ammonia = outlet_component_reference("effluent", 0)
    measurements = (
        Measurement("nh4", effluent_ammonia, "mg N/L", 0.0, nh4_high, analyzer, analyzer_params),
        Measurement("nh4_ideal", effluent_ammonia, "mg N/L", 0.0, nh4_high),
        Measurement("tank_volume", StateReference("reject_tank", None, ("volume_m3",)), "m3", 0.0, config.reject_tank_max),
        Measurement("main_flow", inlet_flow_reference("main"), "m3/h", config.min_flow, main_flow_high),
        Measurement("reject_flow", port_flow_reference(Port("reject_tank", RETURN_DRAW)), "m3/h", 0.0, config.q_reject_max),
        Measurement(
            "reject_shortfall_volume", IntervalIntegral("draw_shortfall", "shortfall"), "m3", 0.0, config.q_reject_max * config.dt_h
        ),
        Measurement("overflow_flow", outlet_flow_reference("overflow"), "m3/h", 0.0, config.reject_production),
    )

    def stream(port: EquipmentPort, flow_low: float, flow_high: float, concentration: float) -> Inlet:
        return Inlet(port, (flow_low, flow_high), ((concentration,), (concentration,)), (TEMPERATURE_K, TEMPERATURE_K), (PRESSURE_PA, PRESSURE_PA))

    flowsheet = Plant(
        equipment,
        (
            Transfer(EquipmentPort("reject_tank", RETURN_DRAW), EquipmentPort("mixer", "reject")),
            Transfer(EquipmentPort("mixer", "out"), EquipmentPort("plant", "in")),
        ),
        {
            "main": stream(EquipmentPort("mixer", "main"), config.min_flow, main_flow_high, config.influent_nh4),
            "production": stream(
                EquipmentPort("reject_tank", "production"), config.reject_production, config.reject_production, config.reject_nh4
            ),
        },
        {"effluent": EquipmentPort("plant", "out"), "overflow": EquipmentPort("reject_tank", "overflow")},
        measurements,
        (LedgerSpec("draw_shortfall", {"shortfall": "m3/h"}, draw_shortfall_read("reject_tank", RETURN_DRAW, RETURN_FLOW_SIGNAL)),),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        volume = config.reject_tank_max * config.reject_tank_initial_fraction
        return {
            "reject_tank": tank.initial_state(volume, jnp.asarray([volume * config.reject_nh4])),
            "plant": jnp.asarray([config.nh4_baseline]),
        }

    return flowsheet.bind(
        (config.dt_h, "h"),
        1,
        initial_state,
        {"reject_tank.capacity_active": 0, f"reject_tank.{DRAW_INTERLOCK}": 0},
        integrator="euler",
    )
