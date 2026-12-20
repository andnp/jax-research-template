from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Inlet, Measurement, Plant, Transfer
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.disturbances.types import DISTURBANCE_RAIN_STORM
from process_control.fields import PrescribedContext
from process_control.instrumentation import (
    FlowMeterInstrument,
    FlowMeterParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import ZERO_CELSIUS
from process_control.measurements import ActuatorOutput, ScaleReference, inlet_flow_reference
from process_control.model import BoundModel, Params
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
    with jax.ensure_compile_time_eval():
        flow_high_lpm = jnp.asarray(_flow_sensor_high(config))
        flow_high = float(flow_lpm_to_m3h(flow_high_lpm))
    temperature = Exogenous("temperature", "degC", 0.0, 57.0)

    def pump(name: str, high: float) -> Action:
        params = PumpInstrumentParams(jnp.asarray(high), jnp.asarray(config.turndown), jnp.asarray(config.dose_line_delay))
        return Action(
            name,
            "mol/min",
            0.0,
            high,
            MeteringPumpInstrument(config.dt, config.dose_line_delay),
            params,
            output_unit="mol/h",
        )

    def stage(name: str, unit: ReactiveCSTR, volume: float, signal: str, dose: Action) -> Equipment:
        return Equipment(
            name, unit, ReactiveCSTRParams(volume), finite_only_policy(), {"temperature": temperature, signal: dose}
        )

    def ph(name: str, order: int, t90: float, noise_std: float, node: str) -> Measurement:
        params = ResponseAnalyzerParams(
            jnp.asarray(t90), jnp.asarray(0.0), jnp.asarray(14.0), jnp.asarray(noise_std), jnp.asarray(0.0)
        )
        return Measurement(name, _ph_read(analyzer, node), "pH", 0.0, 14.0, ResponseAnalyzerInstrument(order=order), params)

    t90 = config.ph_t90_min * HOURS_PER_MINUTE
    flow_params = FlowMeterParams(
        jnp.asarray(0.0),
        jnp.asarray(flow_high),
        jnp.asarray(config.flow_noise_std / (LITRES_PER_CUBIC_METRE * HOURS_PER_MINUTE)),
        jnp.asarray(0.0),
        jnp.asarray(0.0),
    )
    plant = Plant(
        (
            stage("stage_1", stage_1, config.volume_1, pump_1_signal, pump("pump_1", config.pump_1_max)),
            stage("stage_2", stage_2, config.volume_2, pump_2_signal, pump("pump_2", config.pump_2_max)),
        ),
        (Transfer(EquipmentPort("stage_1", "out"), EquipmentPort("stage_2", "in")),),
        {
            "influent": Inlet(
                EquipmentPort("stage_1", "in"), (0.0, flow_high), ((-20.0, 0.0), (20.0, 20.0)), (273.0, 330.0), (80_000.0, 120_000.0)
            )
        },
        {"effluent": EquipmentPort("stage_2", "out")},
        (
            ph("ph_1", 2, t90, config.ph_noise_std, "stage_1"),
            ph("ph_2", 2, t90, config.ph_noise_std, "stage_2"),
            ph("ph_1_reference", 0, 0.0, 0.0, "stage_1"),
            ph("ph_2_reference", 0, 0.0, 0.0, "stage_2"),
            Measurement("flow", inlet_flow_reference(), "m3/h", 0.0, flow_high, FlowMeterInstrument(), flow_params),
            Measurement(
                "pump_1", ScaleReference(ActuatorOutput(f"stage_1.{pump_1_signal}"), HOURS_PER_MINUTE, "mol/min"), "mol/min", 0.0, config.pump_1_max
            ),
            Measurement(
                "pump_2", ScaleReference(ActuatorOutput(f"stage_2.{pump_2_signal}"), HOURS_PER_MINUTE, "mol/min"), "mol/min", 0.0, config.pump_2_max
            ),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params
        alkalinity = inlets["influent"].components[1]
        charge = analyzer.strong_ion_charge(jnp.reshape(alkalinity, (1,)), jnp.asarray(7.0), jnp.asarray(config.temperature_k))
        concentration = jnp.stack((charge, alkalinity))
        return {"stage_1": concentration, "stage_2": concentration}

    return plant.bind((config.dt * HOURS_PER_MINUTE, "h"), 1, initial_state, {})


def _flow_sensor_high(config: PhNeutralizationConfig) -> float:
    slug = max(config.flow_slug.high, 0.0)
    rain = sum(
        40.0 * spec.mean_magnitude * 10.0
        for spec in config.disturbance_specs
        if spec.type_id == DISTURBANCE_RAIN_STORM
    )
    return config.max_flow + slug + rain
