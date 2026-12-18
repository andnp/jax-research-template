from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import ConstantContext, Phase, PortSpec, PrescribedContext
from process_control.flowsheet import FlowsheetReport, Mixer, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    IntervalIntegral,
    PassthroughInstrument,
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
    draw_shortfall_read,
    inlet_flow_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.inventory import HoldupState, IdentityChart
from process_control.kinetics import ZERO_CELSIUS
from process_control.ledger import LedgerSpec
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.streams import Stream
from process_control.units.holdup import DRAW_INTERLOCK, HoldupParams, OverflowLaw, VariableHoldup, holdup_policy
from process_control.units.monod_uptake import MonodUptakeSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative

from process_control_benchmarks.chlorine.composition import DIURNAL_TEMPERATURE_C
from process_control_benchmarks.reject_water.config import RejectWaterConfig

NITRIFICATION_MAX_RATE = "nitrification_max_rate_mg_n_per_l_h"
AMMONIA_HALF_SATURATION = "ammonia_half_saturation_mg_n_per_l"
TEMPERATURE_K = DIURNAL_TEMPERATURE_C + ZERO_CELSIUS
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
    flowsheet = build_flowsheet(
        {
            "reject_tank": Node(
                tank,
                HoldupParams(v_min_m3=jnp.asarray(config.reject_tank_min_m3), capacity_m3=jnp.asarray(config.reject_tank_max)),
                inputs={"temperature_k": "temperature"},
                policy=holdup_policy(tank),
            ),
            "mixer": Node(Mixer(liquid, ("main", "reject"), context), None, inputs={"temperature_k": "temperature"}, policy=finite_only_policy()),
            "plant": Node(
                plant,
                ReactiveCSTRParams(
                    volume=config.plant_volume,
                    source_params={
                        NITRIFICATION_MAX_RATE: jnp.asarray(config.nitrification_rate),
                        AMMONIA_HALF_SATURATION: jnp.asarray(config.k_nh),
                    },
                ),
                policy=finite_only_policy(),
            ),
        },
        [
            (Port("reject_tank", RETURN_DRAW), Port("mixer", "reject")),
            (Port("mixer", "out"), Port("plant", "in")),
        ],
        {"main": Port("mixer", "main"), "production": Port("reject_tank", "production")},
        {"effluent": Port("plant", "out"), "overflow": Port("reject_tank", "overflow")},
        ledgers=(
            LedgerSpec(
                "draw_shortfall",
                {"shortfall": "m3/h"},
                draw_shortfall_read("reject_tank", RETURN_DRAW, RETURN_FLOW_SIGNAL),
            ),
        ),
    )
    nh4_high = config.nh4_range_high
    main_flow_high = config.max_flow
    reject_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors={
            "nh4": SensorBinding(
                ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.nh4_sample_interval_h),
                "effluent.ammonia_n",
                "nh4_analyzer",
                (),
                "mg N/L",
                _effluent_ammonia,
            ),
            "nh4_ideal": SensorBinding(PassthroughInstrument(), "effluent.ammonia_n", "nh4_ideal", (), "mg N/L", _effluent_ammonia),
            "tank_volume": SensorBinding(PassthroughInstrument(), "reject_tank.volume", "tank_volume", (), "m3", _tank_volume),
            "main_flow": SensorBinding(PassthroughInstrument(), "main.flow", "main_flow", (), "m3/h", inlet_flow_read("main")),
            "reject_flow": SensorBinding(PassthroughInstrument(), "reject_tank.return.flow", "reject_flow", (), "m3/h", _return_flow),
            "reject_shortfall_volume": SensorBinding(
                PassthroughInstrument(), "ledger.draw_shortfall.shortfall", "reject_shortfall_volume", (), "m3", IntervalIntegral("draw_shortfall", "shortfall")
            ),
            "overflow_flow": SensorBinding(PassthroughInstrument(), "overflow.flow", "overflow_flow", (), "m3/h", _overflow_flow),
        },
        actuators={
            "reject": ActuatorBinding(
                reject_pump,
                RETURN_FLOW_SIGNAL,
                "reject_pump",
                (),
                "m3/h",
                _realized_return,
                continuous=reject_pump.continuous_input,
            ),
        },
        loops={},
        signals={
            RETURN_FLOW_SIGNAL: InputSignalSpec((), "m3/h"),
            "temperature": InputSignalSpec((), "K"),
        },
        default_params={
            "nh4_analyzer": ResponseAnalyzerParams(
                jnp.asarray(config.nh4_t90_h),
                jnp.asarray(0.0),
                jnp.asarray(nh4_high),
                jnp.asarray(config.nh4_noise_std),
                jnp.asarray(0.0),
            ),
            "nh4_ideal": None,
            "tank_volume": None,
            "main_flow": None,
            "reject_flow": None,
            "reject_shortfall_volume": None,
            "overflow_flow": None,
            "reject_pump": RampPumpParams(
                jnp.asarray(0.0),
                jnp.asarray(config.q_reject_max),
                jnp.asarray(config.reject_pump_max_ramp_rate),
            ),
        },
    )

    def stream(flow_low: float, flow_high: float, concentration: float) -> dict[str, FieldSpec]:
        return {
            "flow": FieldSpec((), "m3/h", flow_low, flow_high),
            "components": FieldSpec((1,), ("mg N/L",), (concentration,), (concentration,)),
            "temperature_k": FieldSpec((), "K", TEMPERATURE_K, TEMPERATURE_K),
            "pressure_pa": FieldSpec((), "Pa", PRESSURE_PA, PRESSURE_PA),
        }

    specs = Interface(
        actions=(ActionSpec("reject_flow", (), "m3/h", 0.0, config.q_reject_max, "actuator.reject"),),
        exogenous=(
            ExogenousSpec("main", "main", fields=stream(config.min_flow, main_flow_high, config.influent_nh4)),
            ExogenousSpec(
                "production",
                "production",
                fields=stream(config.reject_production, config.reject_production, config.reject_nh4),
            ),
            ExogenousSpec("temperature", "temperature", (), "K", TEMPERATURE_K, TEMPERATURE_K),
        ),
        sensors=(
            SensorSpec("nh4", (), "mg N/L", 0.0, nh4_high, "nh4"),
            SensorSpec("nh4_ideal", (), "mg N/L", 0.0, nh4_high, "nh4_ideal"),
            SensorSpec("tank_volume", (), "m3", 0.0, config.reject_tank_max, "tank_volume"),
            SensorSpec("main_flow", (), "m3/h", config.min_flow, main_flow_high, "main_flow"),
            SensorSpec("reject_flow", (), "m3/h", 0.0, config.q_reject_max, "reject_flow"),
            SensorSpec("reject_shortfall_volume", (), "m3", 0.0, config.q_reject_max * config.dt_h, "reject_shortfall_volume"),
            SensorSpec("overflow_flow", (), "m3/h", 0.0, config.reject_production, "overflow_flow"),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        volume = config.reject_tank_max * config.reject_tank_initial_fraction
        return {
            "reject_tank": tank.initial_state(volume, jnp.asarray([volume * config.reject_nh4])),
            "plant": jnp.asarray([config.nh4_baseline]),
        }

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt_h,
        substeps=1,
        integrator="euler",
        initial_state=initial_state,
        initial_modes={"reject_tank.capacity_active": 0, f"reject_tank.{DRAW_INTERLOCK}": 0},
    )


def _effluent_ammonia(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.outlets["effluent"].components[0]


def _tank_volume(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del inlets, inputs, report
    state = plant["reject_tank"]
    if not isinstance(state, HoldupState):
        raise TypeError("reject tank state must be a HoldupState")
    return state.volume_m3


def _overflow_flow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.outlets["overflow"].flow


def _return_flow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    """The realized return, which the wet-level interlock can starve below the pump command."""
    del plant, inlets, inputs
    return report.streams[Port("reject_tank", RETURN_DRAW)].flow


def _realized_return(report: object) -> jax.Array:
    if not isinstance(report, FlowsheetReport):
        raise TypeError("flowsheet report is required")
    return report.streams[Port("reject_tank", RETURN_DRAW)].flow
