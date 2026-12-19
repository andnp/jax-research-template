from collections.abc import Mapping
from dataclasses import replace

import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Inlet, Measurement, Plant
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.kinetics import ZERO_CELSIUS
from process_control.measurements import (
    DiagnosticReference,
    IntervalIntegral,
    StreamLocation,
    input_signal_reference,
    outlet_component_reference,
    outlet_flow_reference,
    total_solids_reference,
)
from process_control.model import BoundModel, Params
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
    flux = RampPumpParams(jnp.asarray(config.flux_min), jnp.asarray(config.flux_max), jnp.asarray(1e6))
    scour = RampPumpParams(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1e6))
    membrane = Equipment(
        "membrane",
        unit,
        replace(config.membrane, pump_efficiency=config.pump_efficiency),
        membrane_policy(unit),
        {
            FLUX_INPUT: Action("flux", "m/h", config.flux_min, config.flux_max, RampLimitedPump(), flux),
            SCOUR_INPUT: Action("air_scour", "dimensionless", 0.0, 1.0, RampLimitedPump(), scour),
            BACKWASH_INPUT: Action("backwash", "dimensionless", 0.0, 1.0),
        },
    )
    tss_high = config.feed_tss_max
    flow_high = config.feed_flow * (1.0 - 1e-6)
    tmp_high = config.membrane.max_tmp * 2.0
    tmp_analyzer = ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.tmp_sample_interval_h)
    tmp_params = ResponseAnalyzerParams(
        jnp.asarray(config.tmp_t90_h), jnp.asarray(0.0), jnp.asarray(tmp_high), jnp.asarray(config.tmp_noise_std), jnp.asarray(0.0)
    )
    measurements = (
        Measurement("tmp", DiagnosticReference("membrane", "tmp_pa"), "Pa", 0.0, tmp_high, tmp_analyzer, tmp_params),
        Measurement("tmp_ideal", DiagnosticReference("membrane", "tmp_pa"), "Pa", 0.0, tmp_high),
        Measurement("permeate_flow", outlet_flow_reference("permeate"), "m3/h", 0.0, flow_high),
        Measurement("feed_tss", total_solids_reference(StreamLocation.INLET, "feed", schema), "g/m3", config.feed_tss_min, tss_high),
        Measurement("permeate_tss", outlet_component_reference("permeate", "tss"), "g/m3", 0.0, tss_high),
        Measurement("backwash_time", IntervalIntegral("membrane", "backwash_time"), "h", 0.0, 1e6),
        Measurement("cip_time", IntervalIntegral("membrane", "cip_time"), "h", 0.0, 1e6),
        Measurement("permeate_volume", IntervalIntegral("membrane.permeate", "volume"), "m3", 0.0, 1e9),
        Measurement("pumping_energy", IntervalIntegral("membrane", "pumping_energy"), "kWh", 0.0, 1e9),
        Measurement("flux", input_signal_reference(f"membrane.{FLUX_INPUT}"), "m/h", config.flux_min, config.flux_max),
        Measurement("air_scour", input_signal_reference(f"membrane.{SCOUR_INPUT}"), "dimensionless", 0.0, 1.0),
    )
    feed = Inlet(
        EquipmentPort("membrane", "feed"),
        (config.feed_flow, config.feed_flow),
        ((config.feed_tss_min,), (tss_high,)),
        (TEMPERATURE_K, TEMPERATURE_K),
        (PRESSURE_PA, PRESSURE_PA),
    )
    plant = Plant(
        (membrane,),
        (),
        {"feed": feed},
        {"permeate": EquipmentPort("membrane", "permeate"), "retentate": EquipmentPort("membrane", "retentate")},
        measurements,
        (membrane_ledger(),),
    )
    return plant.bind(
        (config.dt_h, "h"),
        1,
        _initial_state,
        {
            f"membrane.{BACKWASH_ACTIVE}": 0,
            f"membrane.{BACKWASH_LATCHED}": 0,
            f"membrane.{CIP_ACTIVE}": 0,
        },
    )


def _initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
    del params, inlets
    return {"membrane": initial_unit_state()}
