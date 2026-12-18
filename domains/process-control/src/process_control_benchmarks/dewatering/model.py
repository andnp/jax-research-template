from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.flowsheet import FlowsheetReport, Node, Port, RhsEvaluation, build_flowsheet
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
)
from process_control.integration_policy import finite_only_policy
from process_control.integration_records import IntegrationContext
from process_control.inventory import HoldupState, IdentityChart, reconstruct
from process_control.kinetics import ZERO_CELSIUS
from process_control.ledger import LedgerSpec
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.sensors.response_time import SensorState
from process_control.streams import Stream
from process_control.units.dewatering import DewateringPress
from process_control.units.holdup import (
    DRAW_INTERLOCK,
    HoldupParams,
    OverflowLaw,
    VariableHoldup,
    holdup_policy,
)
from process_control_benchmarks.dewatering.config import DewateringConfig

ATMOSPHERIC_PRESSURE_PA = 101_325.0
TEMPERATURE_K = 20.0 + ZERO_CELSIUS
PRESS_DRAW = "press_feed"
_PRESS_DRAW_SHORTFALL = draw_shortfall_read("tank", PRESS_DRAW, "belt_flow")


@jax_dataclass
class GatedAnalyzerState:
    analyzer: SensorState


@dataclass(frozen=True)
class GatedDewateringAnalyzer:
    initial_value: float
    sample_interval_h: float
    noise_period_h: float

    def _adapter(self) -> ResponseAnalyzerInstrument:
        return ResponseAnalyzerInstrument(order=1, noise_period_h=self.noise_period_h, sample_interval_h=self.sample_interval_h)

    def reset(self, initial: jax.Array, key: jax.Array, params: ResponseAnalyzerParams) -> GatedAnalyzerState:
        active = initial[1] > 1e-6
        value = jnp.where(active, initial[0], jnp.asarray(self.initial_value))
        return GatedAnalyzerState(self._adapter().reset(value, key, params))

    def reading(self, state: GatedAnalyzerState) -> jax.Array:
        return self._adapter().reading(state.analyzer)

    def sample(
        self,
        state: GatedAnalyzerState,
        value: jax.Array,
        params: ResponseAnalyzerParams,
        dt: float | jax.Array,
        key: jax.Array,
    ) -> tuple[GatedAnalyzerState, jax.Array]:
        next_analyzer, reading = self._adapter().sample(state.analyzer, value[0], params, dt, key)
        active = value[1] > 1e-6
        def hold_reading(new: jax.Array, old: jax.Array) -> jax.Array:
            return jnp.where(active, new, old)

        analyzer = jax.tree.map(hold_reading, next_analyzer, state.analyzer)
        return GatedAnalyzerState(analyzer), jnp.where(active, reading, self.reading(state))


def dewatering_schema() -> ComponentSchema:
    return ComponentSchema(
        names=("tss",),
        particulate=(True,),
        tss_factor=(1.0,),
        bases=(ComponentBasis("g/m3", Quantity.PROXY, "TSS"),),
    )


def build_dewatering_model(config: DewateringConfig) -> BoundModel:
    schema = dewatering_schema()
    context = PrescribedContext(pressure_pa=ATMOSPHERIC_PRESSURE_PA)
    tank = VariableHoldup(
        schema,
        inlets=("feed",),
        draws=(PRESS_DRAW,),
        overflow="overflow",
        chart=IdentityChart(),
        overflow_law=OverflowLaw.CAPACITY,
        context=context,
    )
    press = DewateringPress(schema, context)
    flowsheet = build_flowsheet(
        {
            "tank": Node(
                tank,
                HoldupParams(v_min_m3=jnp.asarray(config.tank_min_volume), capacity_m3=jnp.asarray(config.tank_volume_max)),
                inputs={"q_press_feed": "belt_flow", "temperature_k": "temperature"},
                policy=holdup_policy(tank),
            ),
            "press": Node(
                press,
                config.press,
                inputs={
                    "polymer_dose": "polymer_dose",
                    "belt_flow": "belt_flow",
                    "polymer_demand": "polymer_demand",
                    "temperature_k": "temperature",
                },
                policy=finite_only_policy(),
            ),
        },
        [
            (Port("tank", PRESS_DRAW), Port("press", "feed")),
        ],
        {"feed": Port("tank", "feed")},
        {
            "cake": Port("press", "cake"),
            "filtrate": Port("press", "filtrate"),
            "bypass": Port("press", "bypass"),
            "overflow": Port("tank", "overflow"),
        },
        ledgers=(
            LedgerSpec(
                "dewatering",
                {
                    "polymer_mass_kg": "kg/h",
                    "cake_volume": "m3/h",
                    "overflow_volume": "m3/h",
                    "filtrate_solids_kg": "kg/h",
                    "press_shortfall": "m3/h",
                },
                _dewatering_rates,
            ),
        ),
    )
    polymer_pump = RampLimitedPump()
    belt_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors={
            "dryness": SensorBinding(
                GatedDewateringAnalyzer(
                    initial_value=0.5 * (config.press.base_dryness + config.press.max_dryness),
                    sample_interval_h=0.0,
                    noise_period_h=config.dt_h,
                ),
                "press.cake.components",
                "dryness_analyzer",
                (),
                "fraction",
                _cake_dryness,
            ),
            "dryness_ideal": SensorBinding(
                PassthroughInstrument(),
                "press.cake.components",
                "dryness_ideal",
                (),
                "fraction",
                _cake_dryness_ideal,
            ),
            "filtrate_tss": SensorBinding(
                GatedDewateringAnalyzer(0.0, config.filtrate_sample_interval_h, config.dt_h),
                "press.filtrate.components",
                "filtrate_analyzer",
                (),
                "g/m3",
                _filtrate_tss,
            ),
            "filtrate_ideal": SensorBinding(
                PassthroughInstrument(),
                "press.filtrate.components",
                "filtrate_ideal",
                (),
                "g/m3",
                _filtrate_tss_ideal,
            ),
            "throughput": SensorBinding(
                PassthroughInstrument(), "press.throughput", "throughput", (), "m3/h", _throughput
            ),
            "press_shortfall_volume": SensorBinding(
                PassthroughInstrument(), "ledger.dewatering.press_shortfall", "press_shortfall_volume", (), "m3", IntervalIntegral("dewatering", "press_shortfall")
            ),
            "cake_flow": SensorBinding(
                PassthroughInstrument(), "press.cake.flow", "cake_flow", (), "m3/h", _cake_flow
            ),
            "filtrate_flow": SensorBinding(
                PassthroughInstrument(), "press.filtrate.flow", "filtrate_flow", (), "m3/h", _filtrate_flow
            ),
            "polymer_dose": SensorBinding(
                PassthroughInstrument(), "actuator.polymer.output", "polymer_dose_sensor", (), "mg/L", _polymer_dose
            ),
            "tank_tss": SensorBinding(
                PassthroughInstrument(), "tank.tss", "tank_tss_sensor", (), "g/m3", _tank_tss
            ),
            "tank_volume": SensorBinding(
                PassthroughInstrument(), "tank.volume", "tank_volume_sensor", (), "m3", _tank_volume
            ),
            "overflow": SensorBinding(
                PassthroughInstrument(), "tank.overflow.flow", "overflow_sensor", (), "m3/h", _overflow
            ),
            "polymer_mass": SensorBinding(
                PassthroughInstrument(), "ledger.dewatering.polymer_mass_kg", "polymer_mass", (), "kg", IntervalIntegral("dewatering", "polymer_mass_kg")
            ),
            "cake_volume": SensorBinding(
                PassthroughInstrument(), "ledger.dewatering.cake_volume", "cake_volume", (), "m3", IntervalIntegral("dewatering", "cake_volume")
            ),
            "overflow_volume": SensorBinding(
                PassthroughInstrument(), "ledger.dewatering.overflow_volume", "overflow_volume", (), "m3", IntervalIntegral("dewatering", "overflow_volume")
            ),
            "filtrate_solids_kg": SensorBinding(
                PassthroughInstrument(), "ledger.dewatering.filtrate_solids_kg", "filtrate_solids_kg", (), "kg", IntervalIntegral("dewatering", "filtrate_solids_kg")
            ),
        },
        actuators={
            "polymer": ActuatorBinding(
                polymer_pump,
                "polymer_dose",
                "polymer_pump",
                (),
                "mg/L",
                continuous=polymer_pump.continuous_input,
            ),
            "belt": ActuatorBinding(
                belt_pump,
                "belt_flow",
                "belt_pump",
                (),
                "m3/h",
                continuous=belt_pump.continuous_input,
            ),
        },
        loops={},
        signals={
            "polymer_dose": InputSignalSpec((), "mg/L"),
            "belt_flow": InputSignalSpec((), "m3/h"),
            "polymer_demand": InputSignalSpec((), "dimensionless"),
            "temperature": InputSignalSpec((), "K"),
        },
        default_params={
            "dryness_analyzer": ResponseAnalyzerParams(
                jnp.asarray(config.dryness_t90_h),
                jnp.asarray(0.0),
                jnp.asarray(config.press.max_dryness),
                jnp.asarray(config.dryness_noise_std),
                jnp.asarray(0.0),
            ),
            "dryness_ideal": None,
            "filtrate_analyzer": ResponseAnalyzerParams(
                jnp.asarray(config.filtrate_t90_h),
                jnp.asarray(0.0),
                jnp.asarray(config.filtrate_range_high),
                jnp.asarray(config.filtrate_noise_std),
                jnp.asarray(0.0),
            ),
            "filtrate_ideal": None,
            "throughput": None,
            "press_shortfall_volume": None,
            "cake_flow": None,
            "filtrate_flow": None,
            "polymer_dose_sensor": None,
            "tank_tss_sensor": None,
            "tank_volume_sensor": None,
            "overflow_sensor": None,
            "polymer_mass": None,
            "cake_volume": None,
            "overflow_volume": None,
            "filtrate_solids_kg": None,
            "polymer_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.dose_max), jnp.asarray(1e6)),
            "belt_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.press.max_throughput), jnp.asarray(1e6)),
        },
    )

    def stream(flow_low: float, flow_high: float, tss_low: float, tss_high: float) -> dict[str, FieldSpec]:
        return {
            "flow": FieldSpec((), "m3/h", flow_low, flow_high),
            "components": FieldSpec((1,), ("g/m3",), (tss_low,), (tss_high,)),
            "temperature_k": FieldSpec((), "K", TEMPERATURE_K, TEMPERATURE_K),
            "pressure_pa": FieldSpec((), "Pa", ATMOSPHERIC_PRESSURE_PA, ATMOSPHERIC_PRESSURE_PA),
        }

    specs = Interface(
        actions=(
            ActionSpec("polymer_dose", (), "mg/L", 0.0, config.dose_max, "actuator.polymer"),
            ActionSpec("belt_flow", (), "m3/h", 0.0, config.press.max_throughput, "actuator.belt"),
        ),
        exogenous=(
            ExogenousSpec(
                "feed", "feed", fields=stream(config.q_in_min, config.q_in_max, config.feed_tss_min, config.feed_tss_max)
            ),
            ExogenousSpec(
                "polymer_demand",
                "polymer_demand",
                (),
                "dimensionless",
                float(jnp.exp(-config.polymer_demand_clip)),
                float(jnp.exp(config.polymer_demand_clip)),
            ),
            ExogenousSpec("temperature", "temperature", (), "K", TEMPERATURE_K, TEMPERATURE_K),
        ),
        sensors=(
            SensorSpec("dryness", (), "fraction", 0.0, config.press.max_dryness, "dryness"),
            SensorSpec("dryness_ideal", (), "fraction", 0.0, config.press.max_dryness, "dryness_ideal"),
            SensorSpec("filtrate_tss", (), "g/m3", 0.0, config.filtrate_range_high, "filtrate_tss"),
            SensorSpec("filtrate_ideal", (), "g/m3", 0.0, config.filtrate_range_high, "filtrate_ideal"),
            SensorSpec("throughput", (), "m3/h", 0.0, config.press.max_throughput, "throughput"),
            SensorSpec("press_shortfall_volume", (), "m3", 0.0, config.press.max_throughput * config.dt_h, "press_shortfall_volume"),
            SensorSpec("cake_flow", (), "m3/h", 0.0, config.press.max_throughput, "cake_flow"),
            SensorSpec("filtrate_flow", (), "m3/h", 0.0, config.press.max_throughput, "filtrate_flow"),
            SensorSpec("polymer_dose", (), "mg/L", 0.0, config.dose_max, "polymer_dose"),
            SensorSpec("tank_tss", (), "g/m3", 0.0, config.feed_tss_max, "tank_tss"),
            SensorSpec("tank_volume", (), "m3", 0.0, config.tank_volume_max, "tank_volume"),
            SensorSpec("overflow", (), "m3/h", 0.0, config.q_in_max, "overflow"),
            SensorSpec(
                "polymer_mass", (), "kg", 0.0, config.dose_max * config.press.max_throughput * config.dt_h / 1000.0, "polymer_mass"
            ),
            SensorSpec("cake_volume", (), "m3", 0.0, config.press.max_throughput * config.dt_h, "cake_volume"),
            SensorSpec("overflow_volume", (), "m3", 0.0, config.q_in_max * config.dt_h, "overflow_volume"),
            SensorSpec(
                "filtrate_solids_kg", (), "kg", 0.0, config.feed_tss_max * config.q_in_max * config.dt_h / 1000.0, "filtrate_solids_kg"
            ),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params
        feed = inlets["feed"]
        volume = config.tank_volume_max * config.tank_init_fraction
        return {"tank": tank.initial_state(volume, jnp.asarray([volume * feed.components[0]]))}

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt_h,
        substeps=1,
        initial_state=initial_state,
        initial_modes={"tank.capacity_active": 0, f"tank.{DRAW_INTERLOCK}": 0},
        integrator="rk4",
    )


def _cake_dryness(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    stream = report.streams[Port("press", "cake")]
    active = stream.flow
    return jnp.stack((stream.components[0] / 1e6, active))


def _cake_dryness_ideal(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("press", "cake")].components[0] / 1e6


def _filtrate_tss(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    stream = report.streams[Port("press", "filtrate")]
    return jnp.stack((stream.components[0], stream.flow))


def _filtrate_tss_ideal(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("press", "filtrate")].components[0]


def _throughput(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("press", "cake")].flow + report.streams[Port("press", "filtrate")].flow


def _cake_flow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("press", "cake")].flow


def _filtrate_flow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("press", "filtrate")].flow


def _polymer_dose(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, report
    return inputs["polymer_dose"]


def _tank_tss(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del inlets, inputs, report
    state = plant["tank"]
    if not isinstance(state, HoldupState):
        raise TypeError("tank state must be a HoldupState")
    return reconstruct(IdentityChart(), state).concentrations[0]


def _tank_volume(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del inlets, inputs, report
    state = plant["tank"]
    if not isinstance(state, HoldupState):
        raise TypeError("tank state must be a HoldupState")
    return state.volume_m3


def _overflow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.streams[Port("tank", "overflow")].flow


def _dewatering_rates(
    state: Mapping[str, object],
    evaluation: RhsEvaluation,
    inputs: Mapping[str, jax.Array],
    context: IntegrationContext,
) -> Mapping[str, jax.Array]:
    streams = evaluation.streams
    cake = streams[Port("press", "cake")]
    filtrate = streams[Port("press", "filtrate")]
    overflow = streams[Port("tank", "overflow")]
    throughput = cake.flow + filtrate.flow
    return {
        "polymer_mass_kg": inputs["polymer_dose"] * throughput / 1000.0,
        "cake_volume": cake.flow,
        "overflow_volume": overflow.flow,
        "filtrate_solids_kg": filtrate.components[0] * filtrate.flow / 1000.0,
        "press_shortfall": _PRESS_DRAW_SHORTFALL(state, evaluation, inputs, context)["shortfall"],
    }
