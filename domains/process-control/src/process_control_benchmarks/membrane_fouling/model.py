from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.components import ComponentSchema
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    IntervalIntegral,
    PassthroughActuator,
    PassthroughInstrument,
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
    actuator_output_signal,
)
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
from process_control.streams import Stream
from process_control.units.membrane import (
    BACKWASH_ACTIVE,
    BACKWASH_INPUT,
    BACKWASH_LATCHED,
    CIP_ACTIVE,
    FLUX_INPUT,
    SCOUR_INPUT,
    MembraneFiltration,
    initial_unit_state,
    membrane_ledger,
    membrane_policy,
    membrane_schema,
)
from process_control_benchmarks.membrane_fouling.config import MembraneFoulingConfig

TEMPERATURE_K = 20.0 + ZERO_CELSIUS
PRESSURE_PA = 101_325.0


def build_membrane_model(config: MembraneFoulingConfig) -> BoundModel:
    schema = membrane_schema()
    unit = MembraneFiltration(schema)
    flowsheet = build_flowsheet(
        {
            "membrane": Node(
                unit,
                replace(config.membrane, pump_efficiency=config.pump_efficiency),
                policy=membrane_policy(unit),
            )
        },
        (),
        {"feed": Port("membrane", "feed")},
        {"permeate": Port("membrane", "permeate"), "retentate": Port("membrane", "retentate")},
        ledgers=(membrane_ledger(),),
    )
    flux_pump = RampLimitedPump()
    scour_pump = RampLimitedPump()
    actuators: dict[str, ActuatorBinding] = {
        FLUX_INPUT: ActuatorBinding(
            flux_pump,
            f"membrane.{FLUX_INPUT}",
            "flux",
            (),
            "m/h",
            continuous=flux_pump.continuous_input,
        ),
        SCOUR_INPUT: ActuatorBinding(
            scour_pump,
            f"membrane.{SCOUR_INPUT}",
            "air_scour",
            (),
            "dimensionless",
            continuous=scour_pump.continuous_input,
        ),
        BACKWASH_INPUT: ActuatorBinding(
            PassthroughActuator(), f"membrane.{BACKWASH_INPUT}", "backwash", (), "dimensionless"
        ),
    }
    instrumentation = Instrumentation(
        sensors={
            "tmp": SensorBinding(
                ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.tmp_sample_interval_h),
                "membrane.tmp_pa",
                "tmp_sensor",
                (),
                "Pa",
                _diagnostic_read("tmp_pa"),
            ),
            "tmp_ideal": SensorBinding(
                PassthroughInstrument(), "membrane.tmp_pa", "tmp_ideal", (), "Pa", _diagnostic_read("tmp_pa")
            ),
            "permeate_flow": SensorBinding(
                PassthroughInstrument(), "permeate.flow", "permeate_flow", (), "m3/h", _outlet_flow("permeate")
            ),
            "feed_tss": SensorBinding(
                PassthroughInstrument(), "feed.tss", "feed_tss", (), "g/m3", _feed_tss
            ),
            "permeate_tss": SensorBinding(
                PassthroughInstrument(), "permeate.tss", "permeate_tss", (), "g/m3", _outlet_tss(schema)
            ),
            "backwash_time": SensorBinding(
                PassthroughInstrument(), "ledger.membrane.backwash_time", "backwash_time", (), "h",
                IntervalIntegral("membrane", "backwash_time"),
            ),
            "cip_time": SensorBinding(
                PassthroughInstrument(), "ledger.membrane.cip_time", "cip_time", (), "h",
                IntervalIntegral("membrane", "cip_time"),
            ),
            "permeate_volume": SensorBinding(
                PassthroughInstrument(),
                "ledger.membrane.permeate_volume",
                "permeate_volume",
                (),
                "m3",
                IntervalIntegral("membrane", "permeate_volume"),
            ),
            "pumping_energy": SensorBinding(
                PassthroughInstrument(),
                "ledger.membrane.pumping_energy",
                "pumping_energy",
                (),
                "kWh",
                IntervalIntegral("membrane", "pumping_energy"),
            ),
            "flux": SensorBinding(
                PassthroughInstrument(), actuator_output_signal(FLUX_INPUT), "flux", (), "m/h", _actuator_read(FLUX_INPUT)
            ),
            "air_scour": SensorBinding(
                PassthroughInstrument(), actuator_output_signal(SCOUR_INPUT), "air_scour", (), "dimensionless", _actuator_read(SCOUR_INPUT)
            ),
        },
        actuators=actuators,
        loops={},
        signals={
            f"membrane.{FLUX_INPUT}": InputSignalSpec((), "m/h"),
            f"membrane.{SCOUR_INPUT}": InputSignalSpec((), "dimensionless"),
            f"membrane.{BACKWASH_INPUT}": InputSignalSpec((), "dimensionless"),
        },
        default_params={
            "tmp_sensor": ResponseAnalyzerParams(
                jnp.asarray(config.tmp_t90_h),
                jnp.asarray(0.0),
                jnp.asarray(config.membrane.max_tmp * 2.0),
                jnp.asarray(config.tmp_noise_std),
                jnp.asarray(0.0),
            ),
            "tmp_ideal": None,
            "permeate_flow": None,
            "feed_tss": None,
            "permeate_tss": None,
            "backwash_time": None,
            "cip_time": None,
            "permeate_volume": None,
            "pumping_energy": None,
            "flux": RampPumpParams(jnp.asarray(config.flux_min), jnp.asarray(config.flux_max), jnp.asarray(1e6)),
            "air_scour": RampPumpParams(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1e6)),
            "backwash": jnp.asarray(0.0),
        },
    )
    tss_high = config.feed_tss_max
    flow_high = config.feed_flow * (1.0 - 1e-6)
    return bind(
        flowsheet,
        instrumentation,
        Interface(
            actions=(
                ActionSpec("flux", (), "m/h", config.flux_min, config.flux_max, f"actuator.{FLUX_INPUT}"),
                ActionSpec("air_scour", (), "dimensionless", 0.0, 1.0, f"actuator.{SCOUR_INPUT}"),
                ActionSpec("backwash", (), "dimensionless", 0.0, 1.0, f"actuator.{BACKWASH_INPUT}"),
            ),
            exogenous=(
                ExogenousSpec(
                    "feed",
                    "feed",
                    fields={
                        "flow": FieldSpec((), "m3/h", config.feed_flow, config.feed_flow),
                        "components": FieldSpec((1,), ("g/m3",), (config.feed_tss_min,), (tss_high,)),
                        "temperature_k": FieldSpec((), "K", TEMPERATURE_K, TEMPERATURE_K),
                        "pressure_pa": FieldSpec((), "Pa", PRESSURE_PA, PRESSURE_PA),
                    },
                ),
            ),
            sensors=(
                SensorSpec("tmp", (), "Pa", 0.0, config.membrane.max_tmp * 2.0, "tmp"),
                SensorSpec("tmp_ideal", (), "Pa", 0.0, config.membrane.max_tmp * 2.0, "tmp_ideal"),
                SensorSpec("permeate_flow", (), "m3/h", 0.0, flow_high, "permeate_flow"),
                SensorSpec("feed_tss", (), "g/m3", config.feed_tss_min, tss_high, "feed_tss"),
                SensorSpec("permeate_tss", (), "g/m3", 0.0, tss_high, "permeate_tss"),
                SensorSpec("backwash_time", (), "h", 0.0, 1e6, "backwash_time"),
                SensorSpec("cip_time", (), "h", 0.0, 1e6, "cip_time"),
                SensorSpec("permeate_volume", (), "m3", 0.0, 1e9, "permeate_volume"),
                SensorSpec("pumping_energy", (), "kWh", 0.0, 1e9, "pumping_energy"),
                SensorSpec("flux", (), "m/h", config.flux_min, config.flux_max, "flux"),
                SensorSpec("air_scour", (), "dimensionless", 0.0, 1.0, "air_scour"),
            ),
        ),
        control_period=config.dt_h,
        substeps=1,
        initial_state=_initial_state,
        initial_modes={
            f"membrane.{BACKWASH_ACTIVE}": 0,
            f"membrane.{BACKWASH_LATCHED}": 0,
            f"membrane.{CIP_ACTIVE}": 0,
        },
    )


def _initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
    del params, inlets
    return {"membrane": initial_unit_state()}


def _diagnostic_read(name: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.diagnostics[("membrane", name)]

    return read


def _outlet_flow(name: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets[name].flow

    return read


def _feed_tss(
    plant: Mapping[str, object],
    inlets: Mapping[str, object],
    inputs: Mapping[str, jax.Array],
    report: FlowsheetReport,
) -> jax.Array:
    del plant, inputs, report
    stream = inlets["feed"]
    if not isinstance(stream, Stream):
        raise TypeError("membrane feed must be a stream")
    return stream.schema.tss(stream.components)


def _outlet_tss(schema: ComponentSchema):
    index = schema.index("tss")

    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["permeate"].components[index]

    return read


def _actuator_read(signal: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[actuator_output_signal(signal)]

    return read
