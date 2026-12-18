from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.disturbances.types import DISTURBANCE_RAIN_STORM
from process_control.fields import PrescribedContext
from process_control.flowsheet import Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    FlowMeterInstrument,
    FlowMeterParams,
    InputSignalSpec,
    Instrumentation,
    PassthroughInstrument,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
    SensorBinding,
    actuator_output_signal,
    inlet_flow_read,
    input_signal_read,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import ZERO_CELSIUS
from process_control.model import (
    ActionSpec,
    BoundModel,
    ExogenousSpec,
    FieldSpec,
    Interface,
    Params,
    SensorSpec,
    bind,
)
from process_control.streams import Stream
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams
from process_control.units.stoichiometric_dose import StoichiometricDoseParams, StoichiometricDoseSource

from process_control_benchmarks.ph_neutralization.config import (
    HOURS_PER_MINUTE,
    LITRES_PER_CUBIC_METRE,
    PRESSURE_PA,
    PhNeutralizationConfig,
)
from process_control_benchmarks.ph_neutralization.instruments import (
    MeteringPumpInstrument,
    PumpInstrumentParams,
    _ph_analyzer,
    _ph_read,
)
from process_control_benchmarks.ph_neutralization.units import flow_lpm_to_m3h


def _build_model(config: PhNeutralizationConfig) -> BoundModel:
    schema = ComponentSchema(
        names=("strong_charge", "carbonate"),
        particulate=(False, False),
        tss_factor=(0.0, 0.0),
        bases=(
            ComponentBasis("eq/m3", Quantity.EQUIVALENT, "charge"),
            ComponentBasis("mol/m3", Quantity.SPECIES, "C"),
        ),
    )
    analyzer = _ph_analyzer(config)
    context = PrescribedContext(
        pressure_pa=PRESSURE_PA,
        temperature_signal="temperature",
        temperature_offset_k=ZERO_CELSIUS,
    )
    pump_1_signal = "naoh_1_mol_per_h"
    pump_2_signal = "naoh_2_mol_per_h"
    dose_1 = StoichiometricDoseSource.bind(
        schema,
        "strong_charge",
        pump_1_signal,
        StoichiometricDoseParams(jnp.asarray(1.0)),
    )
    dose_2 = StoichiometricDoseSource.bind(
        schema,
        "strong_charge",
        pump_2_signal,
        StoichiometricDoseParams(jnp.asarray(1.0)),
    )
    stage_1 = ReactiveCSTR(schema, (dose_1,), context=context)
    stage_2 = ReactiveCSTR(schema, (dose_2,), context=context)
    temperature_inputs = {"temperature": "temperature_c"}
    flowsheet = build_flowsheet(
        {
            "stage_1": Node(
                stage_1,
                ReactiveCSTRParams(config.volume_1),
                {**temperature_inputs, pump_1_signal: pump_1_signal},
                policy=finite_only_policy(),
            ),
            "stage_2": Node(
                stage_2,
                ReactiveCSTRParams(config.volume_2),
                {**temperature_inputs, pump_2_signal: pump_2_signal},
                policy=finite_only_policy(),
            ),
        },
        ((Port("stage_1", "out"), Port("stage_2", "in")),),
        {"influent": Port("stage_1", "in")},
        {"effluent": Port("stage_2", "out")},
    )
    with jax.ensure_compile_time_eval():
        flow_high_lpm = jnp.asarray(_flow_sensor_high(config))
        flow_high = float(flow_lpm_to_m3h(flow_high_lpm))
    pump_1 = MeteringPumpInstrument(config.dt, config.dose_line_delay)
    pump_2 = MeteringPumpInstrument(config.dt, config.dose_line_delay)
    instrumentation = Instrumentation(
        sensors={
            "ph_1": SensorBinding(ResponseAnalyzerInstrument(order=2), "stage_1", "ph_1", (), "pH", _ph_read(analyzer, "stage_1")),
            "ph_2": SensorBinding(ResponseAnalyzerInstrument(order=2), "stage_2", "ph_2", (), "pH", _ph_read(analyzer, "stage_2")),
            "ph_1_reference": SensorBinding(
                ResponseAnalyzerInstrument(order=0), "stage_1", "ph_1_reference", (), "pH", _ph_read(analyzer, "stage_1")
            ),
            "ph_2_reference": SensorBinding(
                ResponseAnalyzerInstrument(order=0), "stage_2", "ph_2_reference", (), "pH", _ph_read(analyzer, "stage_2")
            ),
            "flow": SensorBinding(
                FlowMeterInstrument(),
                "influent.flow",
                "flow",
                (),
                "m3/h",
                inlet_flow_read(),
            ),
            "pump_1": SensorBinding(
                PassthroughInstrument(),
                pump_1_signal,
                "pump_1_sensor",
                (),
                "mol/min",
                input_signal_read(actuator_output_signal("pump_1"), HOURS_PER_MINUTE),
            ),
            "pump_2": SensorBinding(
                PassthroughInstrument(),
                pump_2_signal,
                "pump_2_sensor",
                (),
                "mol/min",
                input_signal_read(actuator_output_signal("pump_2"), HOURS_PER_MINUTE),
            ),
        },
        actuators={
            "pump_1": ActuatorBinding(pump_1, pump_1_signal, "pump_1", (), "mol/min"),
            "pump_2": ActuatorBinding(pump_2, pump_2_signal, "pump_2", (), "mol/min"),
        },
        loops={},
        signals={
            "temperature_c": InputSignalSpec((), "degC"),
            pump_1_signal: InputSignalSpec((), "mol/h"),
            pump_2_signal: InputSignalSpec((), "mol/h"),
        },
        default_params={
            "ph_1": ResponseAnalyzerParams(
                jnp.asarray(config.ph_t90_min * HOURS_PER_MINUTE), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(config.ph_noise_std), jnp.asarray(0.0)
            ),
            "ph_2": ResponseAnalyzerParams(
                jnp.asarray(config.ph_t90_min * HOURS_PER_MINUTE), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(config.ph_noise_std), jnp.asarray(0.0)
            ),
            "ph_1_reference": ResponseAnalyzerParams(
                jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(0.0), jnp.asarray(0.0)
            ),
            "ph_2_reference": ResponseAnalyzerParams(
                jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(0.0), jnp.asarray(0.0)
            ),
            "flow": FlowMeterParams(
                jnp.asarray(0.0), jnp.asarray(flow_high),
                jnp.asarray(config.flow_noise_std / (LITRES_PER_CUBIC_METRE * HOURS_PER_MINUTE)),
                jnp.asarray(0.0),
                jnp.asarray(0.0),
            ),
            "pump_1": PumpInstrumentParams(jnp.asarray(config.pump_1_max), jnp.asarray(config.turndown), jnp.asarray(config.dose_line_delay)),
            "pump_2": PumpInstrumentParams(jnp.asarray(config.pump_2_max), jnp.asarray(config.turndown), jnp.asarray(config.dose_line_delay)),
            "pump_1_sensor": None,
            "pump_2_sensor": None,
        },
    )
    stream_fields = {
        "flow": FieldSpec((), "m3/h", 0.0, flow_high),
        "components": FieldSpec((2,), ("eq/m3", "mol/m3"), (-20.0, 0.0), (20.0, 20.0)),
        "temperature_k": FieldSpec((), "K", 273.0, 330.0),
        "pressure_pa": FieldSpec((), "Pa", 80_000.0, 120_000.0),
    }
    specs = Interface(
        actions=(
            ActionSpec("pump_1", (), "mol/min", 0.0, config.pump_1_max, "actuator.pump_1"),
            ActionSpec("pump_2", (), "mol/min", 0.0, config.pump_2_max, "actuator.pump_2"),
        ),
        exogenous=(
            ExogenousSpec("influent", "influent", fields=stream_fields),
            ExogenousSpec("temperature", "temperature_c", (), "degC", 0.0, 57.0),
        ),
        sensors=(
            SensorSpec("ph_1", (), "pH", 0.0, 14.0, "ph_1"),
            SensorSpec("ph_2", (), "pH", 0.0, 14.0, "ph_2"),
            SensorSpec("ph_1_reference", (), "pH", 0.0, 14.0, "ph_1_reference"),
            SensorSpec("ph_2_reference", (), "pH", 0.0, 14.0, "ph_2_reference"),
            SensorSpec("flow", (), "m3/h", 0.0, flow_high, "flow"),
            SensorSpec("pump_1", (), "mol/min", 0.0, config.pump_1_max, "pump_1"),
            SensorSpec("pump_2", (), "mol/min", 0.0, config.pump_2_max, "pump_2"),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params
        alkalinity = inlets["influent"].components[1]
        charge = analyzer.strong_ion_charge(jnp.reshape(alkalinity, (1,)), jnp.asarray(7.0), jnp.asarray(config.temperature_k))
        concentration = jnp.stack((charge, alkalinity))
        return {"stage_1": concentration, "stage_2": concentration}

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt * HOURS_PER_MINUTE,
        substeps=1,
        initial_state=initial_state,
        initial_modes={},
    )


def _flow_sensor_high(config: PhNeutralizationConfig) -> float:
    slug = max(config.flow_slug.high, 0.0)
    rain = sum(
        40.0 * spec.mean_magnitude * 10.0
        for spec in config.disturbance_specs
        if spec.type_id == DISTURBANCE_RAIN_STORM
    )
    return config.max_flow + slug + rain
