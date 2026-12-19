from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Inlet, Measurement, PIDLoop, Plant, Transfer
from process_control.controllers.pid_instrument import PIDLoopParams
from process_control.disturbances.types import (
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_RAIN_STORM,
    RAIN_STORM_FLOW_PER_MAGNITUDE,
)
from process_control.fields import ConstantContext
from process_control.instrumentation import (
    FlowMeterInstrument,
    FlowMeterParams,
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.kinetics import ZERO_CELSIUS
from process_control.measurements import (
    inlet_flow_reference,
    input_signal_reference,
    outlet_component_reference,
)
from process_control.model import BoundModel, Params
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE, CHLORINE_DEMAND_TAU, ChlorineDemandSource
from process_control.units.chlorine_dose import ChlorineDoseSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative
from process_control_benchmarks.chlorine.composition import (
    DEMAND_SLUG_AMMONIA_PER_MAGNITUDE,
    DEMAND_SLUG_ORGANICS_PER_MAGNITUDE,
    DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE,
    DIURNAL_AMMONIA_PER_DEMAND_DRIFT,
    DIURNAL_BASE_AMMONIA,
    DIURNAL_BASE_ORGANICS,
    DIURNAL_BASE_TURBIDITY,
    DIURNAL_DEMAND_DRIFT_LIMIT,
    DIURNAL_DEMAND_NOISE_BOUND_SIGMAS,
    DIURNAL_TEMPERATURE_C,
    DIURNAL_TURBIDITY_PER_DEMAND_DRIFT,
    RAIN_STORM_AMMONIA_PER_MAGNITUDE,
    RAIN_STORM_ORGANICS_PER_MAGNITUDE,
    RAIN_STORM_TURBIDITY_PER_MAGNITUDE,
    compute_demand,
)
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.schema import chlorine_schema

# Finite model interfaces cover practical exponential tails while keeping compiled field bounds finite.
_DISTURBANCE_BOUND_MEAN_MULTIPLE = 40.0


DOSE = "segment_0.dose"


def build_chlorine_model(config: ChlorineBenchmarkConfig) -> BoundModel:
    schema = chlorine_schema()
    dose_source = ChlorineDoseSource.bind(schema, "free_chlorine", "dose")
    controller_config = config.controller
    pump = RampPumpParams(
        jnp.asarray(config.pump_min_dose),
        jnp.asarray(config.pump_max_dose),
        jnp.asarray(config.pump_max_ramp_rate),
        jnp.asarray(controller_config.feedforward),
    )
    dose: Action | PIDLoop = Action("dose", "mg/L as Cl2", config.pump_min_dose, config.pump_max_dose, RampLimitedPump(), pump)
    if config.controller_mode == "supervisory":
        loop = PIDLoopParams(
            jnp.asarray(controller_config.kp),
            jnp.asarray(controller_config.ki),
            jnp.asarray(controller_config.kd),
            jnp.asarray(controller_config.feedforward),
            jnp.asarray(config.pump_min_dose),
            jnp.asarray(config.pump_max_dose),
            jnp.asarray(controller_config.mode, dtype=jnp.int32),
            jnp.asarray(controller_config.local_setpoint),
        )
        setpoint = Action("residual_setpoint", "mg/L as Cl2", controller_config.setpoint_min, controller_config.setpoint_max)
        dose = PIDLoop("chlorine_dose", "residual", "mg/L as Cl2", loop, RampLimitedPump(), pump, setpoint)
    equipment = tuple(
        Equipment(
            f"segment_{index}",
            ReactiveCSTR(
                schema,
                (ChlorineDemandSource(schema), *((dose_source,) if index == 0 else ())),
                temperature_input=False,
                projection=nonnegative,
                context=ConstantContext(DIURNAL_TEMPERATURE_C + ZERO_CELSIUS, 101_325.0),
            ),
            ReactiveCSTRParams(
                volume=config.basin_volume_m3 / config.basin_segments,
                source_params={
                    CHLORINE_DEMAND_TAU: jnp.asarray(config.demand_tau_h),
                    CHLORINE_BULK_DECAY_RATE: jnp.asarray(config.bulk_decay_rate_per_h),
                },
            ),
            finite_only_policy(),
            {"dose": dose} if index == 0 else {},
        )
        for index in range(config.basin_segments)
    )
    residual_high = config.residual_range_high
    flow_high = flow_ceiling(config)
    residual = ResponseAnalyzerParams(
        jnp.asarray(config.residual_t90_h),
        jnp.asarray(0.0),
        jnp.asarray(residual_high),
        jnp.asarray(config.residual_noise_std),
        jnp.asarray(config.residual_drift_std_per_sqrt_h),
    )
    flow = FlowMeterParams(
        jnp.asarray(0.0),
        jnp.asarray(flow_high),
        jnp.asarray(config.flow_noise_std),
        jnp.asarray(config.flow_bias),
        jnp.asarray(config.flow_dropout_probability),
    )
    measurements = (
        Measurement(
            "residual", outlet_component_reference("effluent", schema.index("free_chlorine")), "mg/L as Cl2", 0.0, residual_high,
            ResponseAnalyzerInstrument(order=1), residual,
        ),
        Measurement("flow", inlet_flow_reference(), "m3/h", 0.0, flow_high, FlowMeterInstrument(), flow),
        Measurement("realized_dose", input_signal_reference(DOSE), "mg/L as Cl2", config.pump_min_dose, config.pump_max_dose),
    )
    temperature_k = DIURNAL_TEMPERATURE_C + ZERO_CELSIUS
    influent = Inlet(
        EquipmentPort("segment_0", "in"),
        (0.0, flow_high),
        _component_bounds(config),
        (temperature_k, temperature_k),
        (101_325.0, 101_325.0),
    )
    plant = Plant(
        equipment,
        tuple(
            Transfer(EquipmentPort(f"segment_{index}", "out"), EquipmentPort(f"segment_{index + 1}", "in"))
            for index in range(config.basin_segments - 1)
        ),
        {"influent": influent},
        {"effluent": EquipmentPort(f"segment_{config.basin_segments - 1}", "out")},
        measurements,
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        return {f"segment_{index}": jnp.zeros((len(schema.names),)) for index in range(config.basin_segments)}

    return plant.bind((config.dt_h, "h"), 1, initial_state)


def flow_ceiling(config: ChlorineBenchmarkConfig) -> float:
    added_flow = sum(
        RAIN_STORM_FLOW_PER_MAGNITUDE * _DISTURBANCE_BOUND_MEAN_MULTIPLE * spec.mean_magnitude
        for spec in config.disturbance_specs
        if spec.type_id == DISTURBANCE_RAIN_STORM
    )
    return config.max_flow + added_flow


def _component_bounds(config: ChlorineBenchmarkConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    slug_magnitude = sum(
        _DISTURBANCE_BOUND_MEAN_MULTIPLE * spec.mean_magnitude
        for spec in config.disturbance_specs
        if spec.type_id == DISTURBANCE_DEMAND_SLUG
    )
    rain_magnitude = sum(
        _DISTURBANCE_BOUND_MEAN_MULTIPLE * spec.mean_magnitude
        for spec in config.disturbance_specs
        if spec.type_id == DISTURBANCE_RAIN_STORM
    )
    ammonia_high = (
        DIURNAL_BASE_AMMONIA
        + DIURNAL_DEMAND_DRIFT_LIMIT * DIURNAL_AMMONIA_PER_DEMAND_DRIFT
        + DEMAND_SLUG_AMMONIA_PER_MAGNITUDE * slug_magnitude
        + RAIN_STORM_AMMONIA_PER_MAGNITUDE * rain_magnitude
    )
    base_organics_high = DIURNAL_BASE_ORGANICS + config.flow_demand_coefficient * config.max_flow
    organics_high = (
        base_organics_high
        + DEMAND_SLUG_ORGANICS_PER_MAGNITUDE * slug_magnitude
        + RAIN_STORM_ORGANICS_PER_MAGNITUDE * rain_magnitude
    )
    turbidity_noise = DIURNAL_DEMAND_NOISE_BOUND_SIGMAS * config.demand_noise_std
    turbidity_low = min(
        0.0,
        DIURNAL_BASE_TURBIDITY - DIURNAL_TURBIDITY_PER_DEMAND_DRIFT * DIURNAL_DEMAND_DRIFT_LIMIT - turbidity_noise,
    )
    turbidity_high = (
        DIURNAL_BASE_TURBIDITY
        + DIURNAL_TURBIDITY_PER_DEMAND_DRIFT * DIURNAL_DEMAND_DRIFT_LIMIT
        + turbidity_noise
        + DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE * slug_magnitude
        + RAIN_STORM_TURBIDITY_PER_MAGNITUDE * rain_magnitude
    )
    with jax.ensure_compile_time_eval():
        demand_low = min(
            0.0,
            float(compute_demand(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(turbidity_low)))
            - abs(config.demand_offset),
        )
        demand_high = float(
            compute_demand(jnp.asarray(ammonia_high), jnp.asarray(organics_high), jnp.asarray(turbidity_high))
        ) + abs(config.demand_offset)
    low = (0.0, demand_low, 0.0, turbidity_low, 0.0)
    high = (0.0, demand_high, ammonia_high, turbidity_high, organics_high)
    return low, high
