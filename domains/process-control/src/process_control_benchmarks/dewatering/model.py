from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant, Transfer
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.flowsheet import Port, RhsEvaluation
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    draw_shortfall_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.integration_records import IntegrationContext
from process_control.inventory import IdentityChart
from process_control.kinetics import ZERO_CELSIUS
from process_control.ledger import LedgerSpec
from process_control.measurements import (
    IndexReference,
    IntervalIntegral,
    RatioReference,
    ScaleReference,
    StateReference,
    SumReference,
    TupleReference,
    input_signal_reference,
    port_component_reference,
    port_flow_reference,
)
from process_control.model import BoundModel, Params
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
POLYMER_DOSE = "press.polymer_dose"
_PRESS_DRAW_SHORTFALL = draw_shortfall_read("tank", PRESS_DRAW, "press.belt_flow")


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
    temperature = Exogenous("temperature", "K", TEMPERATURE_K, TEMPERATURE_K)
    belt = Action(
        "belt_flow", "m3/h", 0.0, config.press.max_throughput, RampLimitedPump(),
        RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.press.max_throughput), jnp.asarray(1e6)),
    )
    demand_clip = float(jnp.exp(config.polymer_demand_clip))
    equipment = (
        Equipment(
            "press",
            press,
            config.press,
            finite_only_policy(),
            {
                "polymer_dose": Action(
                    "polymer_dose", "mg/L", 0.0, config.dose_max, RampLimitedPump(),
                    RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.dose_max), jnp.asarray(1e6)),
                ),
                "belt_flow": belt,
                "polymer_demand": Exogenous("polymer_demand", "dimensionless", float(jnp.exp(-config.polymer_demand_clip)), demand_clip),
                "temperature_k": temperature,
            },
        ),
        Equipment(
            "tank",
            tank,
            HoldupParams(v_min_m3=jnp.asarray(config.tank_min_volume), capacity_m3=jnp.asarray(config.tank_volume_max)),
            holdup_policy(tank),
            {"q_press_feed": belt, "temperature_k": temperature},
        ),
    )

    def analyzer(t90_h: float, high: float, noise_std: float) -> ResponseAnalyzerParams:
        return ResponseAnalyzerParams(jnp.asarray(t90_h), jnp.asarray(0.0), jnp.asarray(high), jnp.asarray(noise_std), jnp.asarray(0.0))

    throughput_high = config.press.max_throughput
    measurements = (
        Measurement(
            "dryness", _cake_dryness(), "fraction", 0.0, config.press.max_dryness,
            GatedDewateringAnalyzer(
                initial_value=0.5 * (config.press.base_dryness + config.press.max_dryness),
                sample_interval_h=0.0,
                noise_period_h=config.dt_h,
            ),
            analyzer(config.dryness_t90_h, config.press.max_dryness, config.dryness_noise_std),
        ),
        Measurement("dryness_ideal", _cake_dryness_ideal(), "fraction", 0.0, config.press.max_dryness),
        Measurement(
            "filtrate_tss", _filtrate_tss(), "g/m3", 0.0, config.filtrate_range_high,
            GatedDewateringAnalyzer(0.0, config.filtrate_sample_interval_h, config.dt_h),
            analyzer(config.filtrate_t90_h, config.filtrate_range_high, config.filtrate_noise_std),
        ),
        Measurement("filtrate_ideal", _filtrate_tss_ideal(), "g/m3", 0.0, config.filtrate_range_high),
        Measurement("throughput", _throughput(), "m3/h", 0.0, throughput_high),
        Measurement(
            "press_shortfall_volume", IntervalIntegral("dewatering", "press_shortfall"), "m3", 0.0, throughput_high * config.dt_h
        ),
        Measurement("cake_flow", _cake_flow(), "m3/h", 0.0, throughput_high),
        Measurement("filtrate_flow", _filtrate_flow(), "m3/h", 0.0, throughput_high),
        Measurement("polymer_dose", input_signal_reference(POLYMER_DOSE), "mg/L", 0.0, config.dose_max),
        Measurement("tank_tss", _tank_tss(), "g/m3", 0.0, config.feed_tss_max),
        Measurement("tank_volume", StateReference("tank", None, ("volume_m3",)), "m3", 0.0, config.tank_volume_max),
        Measurement("overflow", port_flow_reference(Port("tank", "overflow")), "m3/h", 0.0, config.q_in_max),
        Measurement(
            "polymer_mass", IntervalIntegral("dewatering", "polymer_mass_kg"), "kg",
            0.0, config.dose_max * throughput_high * config.dt_h / 1000.0,
        ),
        Measurement("cake_volume", IntervalIntegral("press.cake", "volume"), "m3", 0.0, throughput_high * config.dt_h),
        Measurement("overflow_volume", IntervalIntegral("tank.overflow", "volume"), "m3", 0.0, config.q_in_max * config.dt_h),
        Measurement(
            "filtrate_solids_kg", IntervalIntegral("dewatering", "filtrate_solids_kg"), "kg",
            0.0, config.feed_tss_max * config.q_in_max * config.dt_h / 1000.0,
        ),
    )
    feed = Inlet(
        EquipmentPort("tank", "feed"),
        (config.q_in_min, config.q_in_max),
        ((config.feed_tss_min,), (config.feed_tss_max,)),
        (TEMPERATURE_K, TEMPERATURE_K),
        (ATMOSPHERIC_PRESSURE_PA, ATMOSPHERIC_PRESSURE_PA),
    )
    plant = Plant(
        equipment,
        (Transfer(EquipmentPort("tank", PRESS_DRAW), EquipmentPort("press", "feed")),),
        {"feed": feed},
        {
            "cake": EquipmentPort("press", "cake"),
            "filtrate": EquipmentPort("press", "filtrate"),
            "bypass": EquipmentPort("press", "bypass"),
            "overflow": EquipmentPort("tank", "overflow"),
        },
        measurements,
        (
            LedgerSpec(
                "dewatering",
                {"polymer_mass_kg": "kg/h", "filtrate_solids_kg": "kg/h", "press_shortfall": "m3/h"},
                _dewatering_rates,
            ),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params
        feed = inlets["feed"]
        volume = config.tank_volume_max * config.tank_init_fraction
        return {"tank": tank.initial_state(volume, jnp.asarray([volume * feed.components[0]]))}

    return plant.bind((config.dt_h, "h"), 1, initial_state, {"tank.capacity_active": 0, f"tank.{DRAW_INTERLOCK}": 0})


def _cake_dryness():
    return TupleReference(
        (ScaleReference(port_component_reference(Port("press", "cake"), 0), 1e-6, "fraction"), port_flow_reference(Port("press", "cake")))
    )


def _cake_dryness_ideal():
    return ScaleReference(port_component_reference(Port("press", "cake"), 0), 1e-6, "fraction")


def _filtrate_tss():
    return TupleReference(
        (port_component_reference(Port("press", "filtrate"), 0), port_flow_reference(Port("press", "filtrate")))
    )


def _filtrate_tss_ideal():
    return port_component_reference(Port("press", "filtrate"), 0)


def _throughput():
    return SumReference((port_flow_reference(Port("press", "cake")), port_flow_reference(Port("press", "filtrate"))))


def _cake_flow():
    return port_flow_reference(Port("press", "cake"))


def _filtrate_flow():
    return port_flow_reference(Port("press", "filtrate"))


def _tank_tss():
    return RatioReference(
        IndexReference(StateReference("tank", None, ("amount_coordinates",)), 0),
        StateReference("tank", None, ("volume_m3",)),
    )


def _dewatering_rates(
    state: Mapping[str, object],
    evaluation: RhsEvaluation,
    inputs: Mapping[str, jax.Array],
    context: IntegrationContext,
) -> Mapping[str, jax.Array]:
    streams = evaluation.streams
    cake = streams[Port("press", "cake")]
    filtrate = streams[Port("press", "filtrate")]
    throughput = cake.flow + filtrate.flow
    return {
        "polymer_mass_kg": inputs[POLYMER_DOSE] * throughput / 1000.0,
        "filtrate_solids_kg": filtrate.components[0] * filtrate.flow / 1000.0,
        "press_shortfall": _PRESS_DRAW_SHORTFALL(state, evaluation, inputs, context)["shortfall"],
    }
