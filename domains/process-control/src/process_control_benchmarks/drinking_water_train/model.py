from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.fields import PrescribedContext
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
    inlet_flow_read,
    input_signal_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import ActionSpec, BoundModel, ExogenousSpec, FieldSpec, Interface, Params, SensorSpec, bind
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
    flowsheet = build_flowsheet(
        {
            "coagulation": Node(
                coagulation,
                coagulation_params,
                {
                    TURBIDITY_INPUT: "raw_turbidity",
                    COAGULANT_DOSE_INPUT: COAGULANT_DOSE_INPUT,
                    "temperature_k": "temperature_k",
                },
                policy=finite_only_policy(),
            ),
            "membrane": Node(
                membrane,
                config.membrane,
                {
                    FLUX_INPUT: "flux",
                    SCOUR_INPUT: "air_scour",
                    BACKWASH_INPUT: BACKWASH_INPUT,
                },
                policy=membrane_policy(membrane),
            ),
            "chlorine_dose": Node(
                chlorine_treatment,
                chlorine_treatment_params,
                {CHLORINE_DOSE_INPUT: CHLORINE_DOSE_INPUT, "temperature_k": "temperature_k"},
                policy=finite_only_policy(),
            ),
            "chlorine": Node(
                chlorine,
                chlorine_params,
                {"temperature_k": "temperature_k"},
                policy=finite_only_policy(),
            ),
        },
        (
            (Port("coagulation", "out"), Port("membrane", "feed")),
            (Port("membrane", "permeate"), Port("chlorine_dose", "feed")),
            (Port("chlorine_dose", "out"), Port("chlorine", "in")),
        ),
        {"feed": Port("coagulation", "feed")},
        {
            "finished_water": Port("chlorine", "out"),
            "retentate": Port("membrane", "retentate"),
        },
        ledgers=(membrane_ledger(),),
    )
    flow_high = config.max_flow
    tss_high = config.turbidity_max * config.coagulation.tss_per_turbidity
    units = tuple(basis.unit for basis in schema.bases)
    lows = (0.0, 2.0, 0.0)
    highs = (tss_high, 10.0, 0.0)
    coagulant_pump = RampLimitedPump()
    chlorine_pump = RampLimitedPump()
    backwash_pump = PassthroughActuator()
    actuators: dict[str, ActuatorBinding] = {
        COAGULANT_DOSE_INPUT: ActuatorBinding(
            coagulant_pump,
            COAGULANT_DOSE_INPUT,
            "coagulant_pump",
            (),
            "mg/L",
            continuous=coagulant_pump.continuous_input,
        ),
        CHLORINE_DOSE_INPUT: ActuatorBinding(
            chlorine_pump,
            CHLORINE_DOSE_INPUT,
            "chlorine_pump",
            (),
            "mg/L as Cl2",
            continuous=chlorine_pump.continuous_input,
        ),
        BACKWASH_INPUT: ActuatorBinding(
            backwash_pump,
            BACKWASH_INPUT,
            "backwash_pump",
            (),
            "dimensionless",
        ),
    }
    instrumentation = Instrumentation(
        sensors={
            "raw_turbidity": SensorBinding(
                PassthroughInstrument(), "raw_turbidity", "raw_turbidity_sensor", (), "NTU",
                input_signal_read("raw_turbidity"),
            ),
            "post_coag_tss": SensorBinding(
                PassthroughInstrument(), "coagulation.out.tss", "post_coag_tss", (), "g/m3",
                _stream_component(Port("coagulation", "out"), schema.index("tss")),
            ),
            "post_coag_doc": SensorBinding(
                PassthroughInstrument(), "coagulation.out.doc", "post_coag_doc", (), "mg/L",
                _stream_component(Port("coagulation", "out"), schema.index("doc")),
            ),
            "tmp": SensorBinding(
                ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
                "membrane.tmp_pa", "tmp_sensor", (), "Pa", _diagnostic_read("tmp_pa"),
            ),
            "tmp_ideal": SensorBinding(
                PassthroughInstrument(), "membrane.tmp_pa", "tmp_ideal", (), "Pa", _diagnostic_read("tmp_pa")
            ),
            "permeate_flow": SensorBinding(
                PassthroughInstrument(), "permeate.flow", "permeate_flow", (), "m3/h",
                _stream_flow(Port("membrane", "permeate"))
            ),
            "permeate_tss": SensorBinding(
                PassthroughInstrument(), "permeate.tss", "permeate_tss", (), "g/m3",
                _stream_component(Port("membrane", "permeate"), schema.index("tss")),
            ),
            "permeate_doc": SensorBinding(
                PassthroughInstrument(), "permeate.doc", "permeate_doc", (), "mg/L",
                _stream_component(Port("membrane", "permeate"), schema.index("doc")),
            ),
            "cl2_residual": SensorBinding(
                ResponseAnalyzerInstrument(order=1, noise_period_h=config.dt_h, sample_interval_h=config.sensor_sample_interval_h),
                "finished_water.free_chlorine", "cl2_sensor", (), "mg/L as Cl2",
                _outlet_component("finished_water", schema.index("free_chlorine")),
            ),
            "cl2_ideal": SensorBinding(
                PassthroughInstrument(), "finished_water.free_chlorine", "cl2_ideal", (), "mg/L as Cl2",
                _outlet_component("finished_water", schema.index("free_chlorine")),
            ),
            "backwash_time": SensorBinding(
                PassthroughInstrument(), "ledger.membrane.backwash_time", "backwash_time", (), "h",
                IntervalIntegral("membrane", "backwash_time"),
            ),
            "permeate_volume": SensorBinding(
                PassthroughInstrument(), "ledger.membrane.permeate_volume", "permeate_volume", (), "m3",
                IntervalIntegral("membrane", "permeate_volume"),
            ),
            "pumping_energy": SensorBinding(
                PassthroughInstrument(), "ledger.membrane.pumping_energy", "pumping_energy", (), "kWh",
                IntervalIntegral("membrane", "pumping_energy"),
            ),
            "coagulant_dose": SensorBinding(
                PassthroughInstrument(), actuator_output_signal(COAGULANT_DOSE_INPUT), "coagulant_dose_sensor",
                (), "mg/L", _actuator_read(COAGULANT_DOSE_INPUT),
            ),
            "chlorine_dose": SensorBinding(
                PassthroughInstrument(), actuator_output_signal(CHLORINE_DOSE_INPUT), "chlorine_dose_sensor",
                (), "mg/L as Cl2", _actuator_read(CHLORINE_DOSE_INPUT),
            ),
            "flow": SensorBinding(
                PassthroughInstrument(), "feed.flow", "flow_sensor", (), "m3/h", inlet_flow_read("feed")
            ),
        },
        actuators=actuators,
        loops={},
        signals={
            COAGULANT_DOSE_INPUT: InputSignalSpec((), "mg/L"),
            CHLORINE_DOSE_INPUT: InputSignalSpec((), "mg/L as Cl2"),
            BACKWASH_INPUT: InputSignalSpec((), "dimensionless"),
            "raw_turbidity": InputSignalSpec((), "NTU"),
            "temperature_k": InputSignalSpec((), "K"),
            "flux": InputSignalSpec((), "m/h"),
            "air_scour": InputSignalSpec((), "dimensionless"),
        },
        default_params={
            "raw_turbidity_sensor": None,
            "post_coag_tss": None,
            "post_coag_doc": None,
            "tmp_sensor": ResponseAnalyzerParams(
                jnp.asarray(config.tmp_t90_h), jnp.asarray(0.0), jnp.asarray(config.membrane.max_tmp * 2.0),
                jnp.asarray(config.tmp_noise_std), jnp.asarray(0.0),
            ),
            "tmp_ideal": None,
            "permeate_flow": None,
            "permeate_tss": None,
            "permeate_doc": None,
            "cl2_sensor": ResponseAnalyzerParams(
                jnp.asarray(config.cl2_t90_h), jnp.asarray(0.0), jnp.asarray(5.0),
                jnp.asarray(config.cl2_noise_std), jnp.asarray(0.0),
            ),
            "cl2_ideal": None,
            "backwash_time": None,
            "permeate_volume": None,
            "pumping_energy": None,
            "coagulant_dose_sensor": None,
            "chlorine_dose_sensor": None,
            "flow_sensor": None,
            "coagulant_pump": RampPumpParams(
                jnp.asarray(0.0), jnp.asarray(config.coagulant_dose_max), jnp.asarray(1e6)
            ),
            "chlorine_pump": RampPumpParams(jnp.asarray(0.0), jnp.asarray(config.cl2_dose_max), jnp.asarray(1e6)),
            "backwash_pump": jnp.asarray(0.0),
        },
    )
    return bind(
        flowsheet,
        instrumentation,
        Interface(
            actions=(
                ActionSpec("coagulant_dose", (), "mg/L", 0.0, config.coagulant_dose_max, f"actuator.{COAGULANT_DOSE_INPUT}"),
                ActionSpec("backwash", (), "dimensionless", 0.0, 1.0, f"actuator.{BACKWASH_INPUT}"),
                ActionSpec("chlorine_dose", (), "mg/L as Cl2", 0.0, config.cl2_dose_max, f"actuator.{CHLORINE_DOSE_INPUT}"),
            ),
            exogenous=(
                ExogenousSpec(
                    "feed",
                    "feed",
                    fields={
                        "flow": FieldSpec((), "m3/h", config.min_flow, flow_high),
                        "components": FieldSpec((len(schema.names),), units, lows, highs),
                        "temperature_k": FieldSpec((), "K", TEMPERATURE_K, TEMPERATURE_K),
                        "pressure_pa": FieldSpec((), "Pa", PRESSURE_PA, PRESSURE_PA),
                    },
                ),
                ExogenousSpec("raw_turbidity", "raw_turbidity", (), "NTU", config.turbidity_min, config.turbidity_max),
                ExogenousSpec("flux", "flux", (), "m/h", 0.0, config.flux_max),
                ExogenousSpec("air_scour", "air_scour", (), "dimensionless", config.air_scour, config.air_scour),
                ExogenousSpec("temperature_k", "temperature_k", (), "K", TEMPERATURE_K, TEMPERATURE_K),
            ),
            sensors=(
                SensorSpec("raw_turbidity", (), "NTU", config.turbidity_min, config.turbidity_max, "raw_turbidity"),
                SensorSpec("post_coag_tss", (), "g/m3", 0.0, tss_high, "post_coag_tss"),
                SensorSpec("post_coag_doc", (), "mg/L", 0.0, 10.0, "post_coag_doc"),
                SensorSpec("tmp", (), "Pa", 0.0, config.membrane.max_tmp * 2.0, "tmp"),
                SensorSpec("tmp_ideal", (), "Pa", 0.0, config.membrane.max_tmp * 2.0, "tmp_ideal"),
                SensorSpec("permeate_flow", (), "m3/h", 0.0, flow_high, "permeate_flow"),
                SensorSpec("permeate_tss", (), "g/m3", 0.0, tss_high, "permeate_tss"),
                SensorSpec("permeate_doc", (), "mg/L", 0.0, 10.0, "permeate_doc"),
                SensorSpec("cl2_residual", (), "mg/L as Cl2", 0.0, 5.0, "cl2_residual"),
                SensorSpec("cl2_ideal", (), "mg/L as Cl2", 0.0, 5.0, "cl2_ideal"),
                SensorSpec("backwash_time", (), "h", 0.0, 1e6, "backwash_time"),
                SensorSpec("permeate_volume", (), "m3", 0.0, 1e9, "permeate_volume"),
                SensorSpec("pumping_energy", (), "kWh", 0.0, 1e9, "pumping_energy"),
                SensorSpec("coagulant_dose", (), "mg/L", 0.0, config.coagulant_dose_max, "coagulant_dose"),
                SensorSpec("chlorine_dose", (), "mg/L as Cl2", 0.0, config.cl2_dose_max, "chlorine_dose"),
                SensorSpec("flow", (), "m3/h", config.min_flow, flow_high, "flow"),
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
    schema = drinking_water_schema()
    chlorine = jnp.zeros((len(schema.names),)).at[schema.index("free_chlorine")].set(1.0)
    return {"membrane": initial_unit_state(), "chlorine": chlorine}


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


def _outlet_component(name: str, index: int):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets[name].components[index]

    return read


def _stream_component(port: Port, index: int):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.streams[port].components[index]

    return read


def _stream_flow(port: Port):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.streams[port].flow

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
