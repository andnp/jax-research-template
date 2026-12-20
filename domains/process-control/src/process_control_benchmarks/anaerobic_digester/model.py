from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Measurement, Plant, Transfer
from process_control.flowsheet import FlowsheetReport
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.measurements import (
    ActuatorOutput,
    input_signal_reference,
    outlet_component_reference,
    outlet_flow_reference,
)
from process_control.model import BoundModel, Params
from process_control.streams import Stream
from process_control.units.anaerobic_digester import (
    AnaerobicDigesterUnit,
    DigesterState,
    digester_feed_schema,
    digester_gas_schema,
    digester_liquid_schema,
    inorganic_carbon_state,
)
from process_control.units.feed_source import FeedSource

from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig

ATMOSPHERIC_PRESSURE_PA = 101_325.0
FEED_NODE = "feed_source"
DIGESTER_NODE = "digester"


FEED_FLOW = f"{FEED_NODE}.flow"
TEMPERATURE = f"{DIGESTER_NODE}.temperature"


def build_anaerobic_digester_model(config: AnaerobicDigesterConfig) -> BoundModel:
    feed_schema = digester_feed_schema()
    liquid_schema = digester_liquid_schema()
    gas_schema = digester_gas_schema()
    digester = AnaerobicDigesterUnit(feed_schema, liquid_schema, gas_schema)
    feed_pump = RampPumpParams(jnp.asarray(config.q_feed_min), jnp.asarray(config.q_feed_max), jnp.asarray(1e6), jnp.asarray(config.q_feed_min))
    heater = RampPumpParams(jnp.asarray(-jnp.inf), jnp.asarray(jnp.inf), jnp.asarray(config.t_ramp_rate), jnp.asarray(35.0))
    equipment = (
        Equipment(
            FEED_NODE,
            FeedSource(feed_schema, config.feed_temperature + 273.15, ATMOSPHERIC_PRESSURE_PA),
            None,
            finite_only_policy(),
            {
                "flow": Action("feed_flow", "m3/d", config.q_feed_min, config.q_feed_max, RampLimitedPump(), feed_pump),
                "components": Exogenous("feed_cod", "mg COD/L", config.feed_cod_min, config.feed_cod_max),
            },
        ),
        Equipment(
            DIGESTER_NODE,
            digester,
            config.digester,
            finite_only_policy(),
            {"temperature": Action("temperature_setpoint", "degC", config.t_min, config.t_max, RampLimitedPump(), heater)},
        ),
    )
    dt_days = config.dt
    analyzer = ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0)
    measurements = (
        Measurement("feed_flow", ActuatorOutput(FEED_FLOW), "m3/d", config.q_feed_min, config.q_feed_max),
        Measurement("temperature", ActuatorOutput(TEMPERATURE), "degC", 0.0, 45.0),
        Measurement(
            "feed_cod", input_signal_reference(f"{FEED_NODE}.components"), "mg COD/L", config.feed_cod_min, config.feed_cod_max,
            analyzer, _response_params(config.cod_t90_h, config.feed_cod_min, config.feed_cod_max, config.cod_noise_std),
        ),
        Measurement(
            "biogas_flow", outlet_flow_reference("biogas"), "m3/d", 0.0, config.biogas_range_high,
            analyzer, _response_params(config.biogas_t90_h, 0.0, config.biogas_range_high, config.biogas_noise_std),
        ),
        Measurement("biogas_flow_ideal", outlet_flow_reference("biogas"), "m3/d", 0.0, config.biogas_range_high),
        Measurement("methane_fraction", outlet_component_reference("biogas", 0), "mol/mol", 0.0, 1.0),
        Measurement(
            "vfa", outlet_component_reference("effluent", 3), "mg COD/L", 0.0, 10_000.0,
            analyzer, _response_params(config.vfa_t90_h, 0.0, 10_000.0, config.vfa_noise_std),
        ),
        Measurement("vfa_ideal", outlet_component_reference("effluent", 3), "mg COD/L", 0.0, 10_000.0),
        Measurement("ph", DigesterPHReference("pH"), "pH", 5.0, 9.0, analyzer, _response_params(config.ph_t90_h, 5.0, 9.0, config.ph_noise_std)),
        Measurement("ph_ideal", DigesterPHReference("pH"), "pH", 5.0, 9.0),
        Measurement(
            "alkalinity", outlet_component_reference("effluent", 7), "mg-CaCO3/L", 0.0, config.alkalinity_range_high,
            analyzer, _response_params(config.vfa_t90_h, 0.0, config.alkalinity_range_high, config.alk_noise_std),
        ),
    )
    plant = Plant(
        equipment,
        (Transfer(EquipmentPort(FEED_NODE, "out"), EquipmentPort(DIGESTER_NODE, "feed")),),
        {},
        {"effluent": EquipmentPort(DIGESTER_NODE, "effluent"), "biogas": EquipmentPort(DIGESTER_NODE, "biogas")},
        measurements,
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        return {DIGESTER_NODE: digester.initial_state(config.feed_cod_mean, config.digester)}

    return plant.bind((config.dt, "h"), 16, initial_state)


def _response_params(t90_h: float, low: float, high: float, noise_std: float) -> ResponseAnalyzerParams:
    return ResponseAnalyzerParams(
        jnp.asarray(t90_h / 24.0), jnp.asarray(low), jnp.asarray(high), jnp.asarray(noise_std), jnp.asarray(0.0)
    )


@dataclass(frozen=True)
class DigesterPHReference:
    unit: str

    def resolve(
        self,
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del inlets, report
        state = plant[DIGESTER_NODE]
        if not isinstance(state, DigesterState):
            raise TypeError("digester state must be a DigesterState")
        temperature = inputs[ActuatorOutput(TEMPERATURE).key]
        return inorganic_carbon_state(state.s_ic, state.alkalinity, temperature)[1]
