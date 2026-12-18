from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, StreamField
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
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
    input_signal_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, Interface, Params, SensorSpec, bind
from process_control.streams import Stream
from process_control.units.anaerobic_digester import (
    AnaerobicDigesterUnit,
    DigesterState,
    digester_feed_schema,
    digester_gas_schema,
    digester_liquid_schema,
    inorganic_carbon_state,
)

from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig

ATMOSPHERIC_PRESSURE_PA = 101_325.0
FEED_NODE = "feed_source"
DIGESTER_NODE = "digester"


@dataclass(frozen=True)
class DigesterFeedSource:
    """Assemble the action-controlled feed stream from its COD scenario signal."""

    schema: ComponentSchema
    temperature_k: float

    @property
    def inlet_ports(self) -> dict[str, PortSpec]:
        return {}

    @property
    def outlet_ports(self) -> dict[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=(LocalField("out", StreamField.FLOW),), reads=(), input_names=("feed_flow",)),
            EvaluationGroup(
                "components", outputs=(LocalField("out", StreamField.COMPONENTS),), reads=(), input_names=("feed_cod",)
            ),
            EvaluationGroup(
                "context",
                outputs=(LocalField("out", StreamField.TEMPERATURE), LocalField("out", StreamField.PRESSURE)),
                reads=(),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("feed_flow", "feed_cod")

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self,
        group_name: str,
        state: None,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, reads, params
        match group_name:
            case "flow":
                return GroupResult((inputs["feed_flow"],))
            case "components":
                return GroupResult((jnp.atleast_1d(inputs["feed_cod"]),))
            case "context":
                return GroupResult((jnp.asarray(self.temperature_k), jnp.asarray(ATMOSPHERIC_PRESSURE_PA)))
            case _:
                raise ValueError(f"digester feed source has no group {group_name!r}")

    def derivatives(
        self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None,
        outlets: Mapping[str, Stream],
    ) -> None:
        del state, inlets, inputs, params
        return None

    def project(self, state: None, params: None) -> None:
        del params
        return state


def build_anaerobic_digester_model(config: AnaerobicDigesterConfig) -> BoundModel:
    feed_schema = digester_feed_schema()
    liquid_schema = digester_liquid_schema()
    gas_schema = digester_gas_schema()
    digester = AnaerobicDigesterUnit(feed_schema, liquid_schema, gas_schema)
    flowsheet = build_flowsheet(
        {
            FEED_NODE: Node(
                DigesterFeedSource(feed_schema, config.feed_temperature + 273.15),
                None,
                inputs={"feed_flow": "feed_flow", "feed_cod": "feed_cod"},
                policy=finite_only_policy(),
            ),
            DIGESTER_NODE: Node(
                digester,
                config.digester,
                inputs={"temperature": "temperature"},
                policy=finite_only_policy(),
            ),
        },
        ((Port(FEED_NODE, "out"), Port(DIGESTER_NODE, "feed")),),
        {},
        {"effluent": Port(DIGESTER_NODE, "effluent"), "biogas": Port(DIGESTER_NODE, "biogas")},
    )
    dt_days = config.dt
    feed_pump = RampLimitedPump()
    temperature_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors={
            "feed_flow": SensorBinding(
                PassthroughInstrument(), actuator_output_signal("feed_flow"), "feed_flow_sensor", (), "m3/d",
                input_signal_read(actuator_output_signal("feed_flow")),
            ),
            "temperature": SensorBinding(
                PassthroughInstrument(), actuator_output_signal("temperature"), "temperature_sensor", (), "degC",
                input_signal_read(actuator_output_signal("temperature")),
            ),
            "feed_cod": SensorBinding(
                ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0),
                "feed_cod", "feed_cod_analyzer", (), "mg COD/L", input_signal_read("feed_cod"),
            ),
            "biogas_flow": SensorBinding(
                ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0),
                "biogas.flow", "biogas_analyzer", (), "m3/d", _biogas_flow,
            ),
            "biogas_flow_ideal": SensorBinding(
                PassthroughInstrument(), "biogas.flow", "biogas_ideal", (), "m3/d", _biogas_flow,
            ),
            "methane_fraction": SensorBinding(
                PassthroughInstrument(), "biogas.components", "methane_fraction", (), "mol/mol", _methane_fraction,
            ),
            "vfa": SensorBinding(
                ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0),
                "effluent.vfa", "vfa_analyzer", (), "mg COD/L", _effluent_component(3),
            ),
            "vfa_ideal": SensorBinding(
                PassthroughInstrument(), "effluent.vfa", "vfa_ideal", (), "mg COD/L", _effluent_component(3),
            ),
            "ph": SensorBinding(
                ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0),
                "digester.pH", "ph_analyzer", (), "pH", _ph,
            ),
            "ph_ideal": SensorBinding(PassthroughInstrument(), "digester.pH", "ph_ideal", (), "pH", _ph),
            "alkalinity": SensorBinding(
                ResponseAnalyzerInstrument(noise_period_h=dt_days, sample_interval_h=config.sensor_sample_interval_h / 24.0),
                "effluent.alkalinity", "alkalinity_analyzer", (), "mg-CaCO3/L", _effluent_component(7),
            ),
        },
        actuators={
            "feed_flow": ActuatorBinding(
                feed_pump,
                "feed_flow",
                "feed_flow_pump",
                (),
                "m3/d",
                continuous=feed_pump.continuous_input,
            ),
            "temperature": ActuatorBinding(
                temperature_pump,
                "temperature",
                "temperature_pump",
                (),
                "degC",
                continuous=temperature_pump.continuous_input,
            ),
        },
        loops={},
        signals={
            "feed_cod": InputSignalSpec((), "mg COD/L"),
            "feed_flow": InputSignalSpec((), "m3/d"),
            "temperature": InputSignalSpec((), "degC"),
        },
        default_params={
            "feed_flow_sensor": None,
            "temperature_sensor": None,
            "feed_cod_analyzer": _response_params(config.cod_t90_h, config.feed_cod_min, config.feed_cod_max, config.cod_noise_std),
            "biogas_analyzer": _response_params(config.biogas_t90_h, 0.0, config.biogas_range_high, config.biogas_noise_std),
            "biogas_ideal": None,
            "methane_fraction": None,
            "vfa_analyzer": _response_params(config.vfa_t90_h, 0.0, 10_000.0, config.vfa_noise_std),
            "vfa_ideal": None,
            "ph_analyzer": _response_params(config.ph_t90_h, 5.0, 9.0, config.ph_noise_std),
            "ph_ideal": None,
            "alkalinity_analyzer": _response_params(config.vfa_t90_h, 0.0, config.alkalinity_range_high, config.alk_noise_std),
            "feed_flow_pump": RampPumpParams(jnp.asarray(config.q_feed_min), jnp.asarray(config.q_feed_max), jnp.asarray(1e6), jnp.asarray(config.q_feed_min)),
            "temperature_pump": RampPumpParams(
                jnp.asarray(-jnp.inf), jnp.asarray(jnp.inf), jnp.asarray(config.t_ramp_rate), jnp.asarray(35.0)
            ),
        },
    )
    interface = Interface(
        actions=(
            ActionSpec("feed_flow", (), "m3/d", config.q_feed_min, config.q_feed_max, "actuator.feed_flow"),
            ActionSpec("temperature_setpoint", (), "degC", config.t_min, config.t_max, "actuator.temperature"),
        ),
        exogenous=(ExogenousSpec("feed_cod", "feed_cod", (), "mg COD/L", config.feed_cod_min, config.feed_cod_max),),
        sensors=(
            SensorSpec("feed_flow", (), "m3/d", config.q_feed_min, config.q_feed_max, "feed_flow"),
            SensorSpec("temperature", (), "degC", 0.0, 45.0, "temperature"),
            SensorSpec("feed_cod", (), "mg COD/L", config.feed_cod_min, config.feed_cod_max, "feed_cod"),
            SensorSpec("biogas_flow", (), "m3/d", 0.0, config.biogas_range_high, "biogas_flow"),
            SensorSpec("biogas_flow_ideal", (), "m3/d", 0.0, config.biogas_range_high, "biogas_flow_ideal"),
            SensorSpec("methane_fraction", (), "mol/mol", 0.0, 1.0, "methane_fraction"),
            SensorSpec("vfa", (), "mg COD/L", 0.0, 10_000.0, "vfa"),
            SensorSpec("vfa_ideal", (), "mg COD/L", 0.0, 10_000.0, "vfa_ideal"),
            SensorSpec("ph", (), "pH", 5.0, 9.0, "ph"),
            SensorSpec("ph_ideal", (), "pH", 5.0, 9.0, "ph_ideal"),
            SensorSpec("alkalinity", (), "mg-CaCO3/L", 0.0, config.alkalinity_range_high, "alkalinity"),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        return {DIGESTER_NODE: digester.initial_state(config.feed_cod_mean, config.digester)}

    return bind(
        flowsheet,
        instrumentation,
        interface,
        control_period=config.dt,
        substeps=16,
        integrator="rk4",
        initial_state=initial_state,
        initial_modes={},
    )


def _response_params(t90_h: float, low: float, high: float, noise_std: float) -> ResponseAnalyzerParams:
    return ResponseAnalyzerParams(
        jnp.asarray(t90_h / 24.0), jnp.asarray(low), jnp.asarray(high), jnp.asarray(noise_std), jnp.asarray(0.0)
    )


def _biogas_flow(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.outlets["biogas"].flow


def _methane_fraction(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del plant, inlets, inputs
    return report.outlets["biogas"].components[0]


def _effluent_component(index: int):
    def read(
        plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["effluent"].components[index]

    return read


def _ph(
    plant: Mapping[str, object], inlets: Mapping[str, object], inputs: Mapping[str, jax.Array], report: FlowsheetReport
) -> jax.Array:
    del inlets, report
    state = plant[DIGESTER_NODE]
    if not isinstance(state, DigesterState):
        raise TypeError("digester state must be a DigesterState")
    temperature = inputs[actuator_output_signal("temperature")]
    return inorganic_carbon_state(state.s_ic, state.alkalinity, temperature)[1]
