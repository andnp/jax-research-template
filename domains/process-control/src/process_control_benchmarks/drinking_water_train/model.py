from collections.abc import Mapping
from dataclasses import replace

import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant, Transfer
from process_control.fields import PrescribedContext
from process_control.flowsheet import Port
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import ZERO_CELSIUS
from process_control.measurements import (
    ActuatorOutput,
    DiagnosticReference,
    IntervalIntegral,
    inlet_flow_reference,
    input_signal_reference,
    outlet_component_reference,
    port_component_reference,
    port_flow_reference,
)
from process_control.model import BoundModel, Params
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE
from process_control.units.chlorine_treatment import (
    CHLORINE_DOSE_INPUT,
    ChlorineBulkDecaySource,
    ChlorineDoseTreatment,
)
from process_control.units.coagulation import (
    COAGULANT_DOSE_INPUT,
    TURBIDITY_INPUT,
    CoagulationUnit,
    drinking_water_schema,
)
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
)
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative

from process_control_benchmarks.drinking_water_train.config import DrinkingWaterTrainConfig

TEMPERATURE_K = 20.0 + ZERO_CELSIUS
PRESSURE_PA = 101_325.0


def build_drinking_water_model(config: DrinkingWaterTrainConfig) -> BoundModel:
    schema = drinking_water_schema()
    context = PrescribedContext(pressure_pa=PRESSURE_PA)
    coagulation = CoagulationUnit(schema, context)
    membrane = MembraneFiltration(schema)
    chlorine_treatment = ChlorineDoseTreatment(schema, context)
    chlorine = ReactiveCSTR(
        schema,
        (ChlorineBulkDecaySource(schema),),
        temperature_input=False,
        projection=nonnegative,
        context=context,
    )
    coagulation_params = replace(
        config.coagulation,
        mean_turbidity=config.turbidity_mean,
        raw_doc=config.raw_doc_mg_l,
        doc_per_ntu=config.doc_per_ntu,
        doc_removal_max=config.doc_removal_max,
        doc_removal_half_dose=config.doc_removal_half_dose,
    )
    chlorine_treatment_params = replace(
        config.chlorination,
        demand_per_tss=config.cl2_demand_per_tss,
        demand_per_doc=config.cl2_demand_per_doc,
    )
    chlorine_params = ReactiveCSTRParams(
        volume=config.contact_basin_volume_m3,
        source_params={
            CHLORINE_BULK_DECAY_RATE: jnp.asarray(config.cl2_decay_rate_per_h),
        },
    )
    flow_high = config.max_flow
    tss_high = config.turbidity_max * config.coagulation.tss_per_turbidity
    max_tmp = config.membrane.max_tmp * 2.0
    temperature = Exogenous("temperature_k", "K", TEMPERATURE_K, TEMPERATURE_K)
    policy = finite_only_policy()

    def ramp(name: str, unit: str, high: float) -> Action:
        return Action(name, unit, 0.0, high, RampLimitedPump(), RampPumpParams(jnp.asarray(0.0), jnp.asarray(high), jnp.asarray(1e6)))

    def analyzer(t90_h: float, high: float, noise_std: float) -> tuple[ResponseAnalyzerInstrument, ResponseAnalyzerParams]:
        instrument = ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h)
        params = ResponseAnalyzerParams(jnp.asarray(t90_h), jnp.asarray(0.0), jnp.asarray(high), jnp.asarray(noise_std), jnp.asarray(0.0))
        return instrument, params

    equipment = (
        Equipment(
            "coagulation",
            coagulation,
            coagulation_params,
            policy,
            {
                TURBIDITY_INPUT: Exogenous("raw_turbidity", "NTU", config.turbidity_min, config.turbidity_max),
                COAGULANT_DOSE_INPUT: ramp("coagulant_dose", "mg/L", config.coagulant_dose_max),
                "temperature_k": temperature,
            },
        ),
        Equipment(
            "membrane",
            membrane,
            config.membrane,
            membrane_policy(membrane),
            {
                FLUX_INPUT: Exogenous("flux", "m/h", 0.0, config.flux_max),
                SCOUR_INPUT: Exogenous("air_scour", "dimensionless", config.air_scour, config.air_scour),
                BACKWASH_INPUT: Action("backwash", "dimensionless", 0.0, 1.0),
            },
        ),
        Equipment(
            "chlorine_dose",
            chlorine_treatment,
            chlorine_treatment_params,
            policy,
            {CHLORINE_DOSE_INPUT: ramp("chlorine_dose", "mg/L as Cl2", config.cl2_dose_max), "temperature_k": temperature},
        ),
        Equipment("chlorine", chlorine, chlorine_params, policy, {"temperature_k": temperature}),
    )
    tss = schema.index("tss")
    doc = schema.index("doc")
    measurements = (
        Measurement(
            "raw_turbidity", input_signal_reference(f"coagulation.{TURBIDITY_INPUT}"), "NTU", config.turbidity_min, config.turbidity_max
        ),
        Measurement("post_coag_tss", _stream_component(Port("coagulation", "out"), tss), "g/m3", 0.0, tss_high),
        Measurement("post_coag_doc", _stream_component(Port("coagulation", "out"), doc), "mg/L", 0.0, 10.0),
        Measurement(
            "tmp", _diagnostic_read("tmp_pa", "Pa"), "Pa", 0.0, max_tmp, *analyzer(config.tmp_t90_h, max_tmp, config.tmp_noise_std)
        ),
        Measurement("tmp_ideal", _diagnostic_read("tmp_pa", "Pa"), "Pa", 0.0, max_tmp),
        Measurement("permeate_flow", _stream_flow(Port("membrane", "permeate")), "m3/h", 0.0, flow_high),
        Measurement("permeate_tss", _stream_component(Port("membrane", "permeate"), tss), "g/m3", 0.0, tss_high),
        Measurement("permeate_doc", _stream_component(Port("membrane", "permeate"), doc), "mg/L", 0.0, 10.0),
        Measurement(
            "cl2_residual",
            _outlet_component("finished_water", schema.index("free_chlorine")),
            "mg/L as Cl2",
            0.0,
            5.0,
            *analyzer(config.cl2_t90_h, 5.0, config.cl2_noise_std),
        ),
        Measurement("cl2_ideal", _outlet_component("finished_water", schema.index("free_chlorine")), "mg/L as Cl2", 0.0, 5.0),
        Measurement("backwash_time", IntervalIntegral("membrane", "backwash_time"), "h", 0.0, 1e6),
        Measurement("permeate_volume", IntervalIntegral("membrane.permeate", "volume"), "m3", 0.0, 1e9),
        Measurement("pumping_energy", IntervalIntegral("membrane", "pumping_energy"), "kWh", 0.0, 1e9),
        Measurement(
            "coagulant_dose", ActuatorOutput(f"coagulation.{COAGULANT_DOSE_INPUT}"), "mg/L", 0.0, config.coagulant_dose_max
        ),
        Measurement(
            "chlorine_dose", ActuatorOutput(f"chlorine_dose.{CHLORINE_DOSE_INPUT}"), "mg/L as Cl2", 0.0, config.cl2_dose_max
        ),
        Measurement("flow", inlet_flow_reference("feed"), "m3/h", config.min_flow, flow_high),
    )
    feed = Inlet(
        EquipmentPort("coagulation", "feed"),
        (config.min_flow, flow_high),
        ((0.0, 2.0, 0.0), (tss_high, 10.0, 0.0)),
        (TEMPERATURE_K, TEMPERATURE_K),
        (PRESSURE_PA, PRESSURE_PA),
    )
    plant = Plant(
        equipment,
        (
            Transfer(EquipmentPort("coagulation", "out"), EquipmentPort("membrane", "feed")),
            Transfer(EquipmentPort("membrane", "permeate"), EquipmentPort("chlorine_dose", "feed")),
            Transfer(EquipmentPort("chlorine_dose", "out"), EquipmentPort("chlorine", "in")),
        ),
        {"feed": feed},
        {
            "finished_water": EquipmentPort("chlorine", "out"),
            "retentate": EquipmentPort("membrane", "retentate"),
        },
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
    schema = drinking_water_schema()
    chlorine = jnp.zeros((len(schema.names),)).at[schema.index("free_chlorine")].set(1.0)
    return {"membrane": initial_unit_state(), "chlorine": chlorine}


def _diagnostic_read(name: str, unit: str):
    return DiagnosticReference("membrane", name, unit)


def _outlet_component(name: str, index: int):
    return outlet_component_reference(name, index)


def _stream_component(port: Port, index: int):
    return port_component_reference(port, index)


def _stream_flow(port: Port):
    return port_flow_reference(port)


