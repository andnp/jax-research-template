from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.chemistry.demand_model import compute_demand
from process_control.components import ComponentSchema
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams
from process_control.disturbances.types import (
    DEMAND_SLUG_AMMONIA_PER_MAGNITUDE,
    DEMAND_SLUG_ORGANICS_PER_MAGNITUDE,
    DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE,
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_RAIN_STORM,
    RAIN_STORM_AMMONIA_PER_MAGNITUDE,
    RAIN_STORM_FLOW_PER_MAGNITUDE,
    RAIN_STORM_ORGANICS_PER_MAGNITUDE,
    RAIN_STORM_TURBIDITY_PER_MAGNITUDE,
)
from process_control.fields import ConstantContext
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    FlowMeterInstrument,
    FlowMeterParams,
    InputSignalSpec,
    Instrumentation,
    LoopBinding,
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
from process_control.scenarios.diurnal_source import (
    DIURNAL_AMMONIA_PER_DEMAND_DRIFT,
    DIURNAL_BASE_AMMONIA,
    DIURNAL_BASE_ORGANICS,
    DIURNAL_BASE_TURBIDITY,
    DIURNAL_DEMAND_DRIFT_LIMIT,
    DIURNAL_DEMAND_NOISE_BOUND_SIGMAS,
    DIURNAL_TEMPERATURE_C,
    DIURNAL_TURBIDITY_PER_DEMAND_DRIFT,
)
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE, CHLORINE_DEMAND_TAU, ChlorineDemandSource
from process_control.units.chlorine_dose import ChlorineDoseSource
from process_control.units.reactive_cstr import ReactiveCSTR, ReactiveCSTRParams, nonnegative
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.schema import chlorine_schema

# Finite model interfaces cover practical exponential tails while keeping compiled field bounds finite.
_DISTURBANCE_BOUND_MEAN_MULTIPLE = 40.0


def build_chlorine_model(config: ChlorineBenchmarkConfig) -> BoundModel:
    schema = chlorine_schema()
    dose_source = ChlorineDoseSource.bind(schema, "free_chlorine", "dose")
    nodes = {}
    for index in range(config.basin_segments):
        name = f"segment_{index}"
        sources = (ChlorineDemandSource(schema), *((dose_source,) if index == 0 else ()))
        unit = ReactiveCSTR(
            schema,
            sources,
            temperature_input=False,
            projection=nonnegative,
            context=ConstantContext(DIURNAL_TEMPERATURE_C + ZERO_CELSIUS, 101_325.0),
        )
        nodes[name] = Node(
            unit,
            ReactiveCSTRParams(
                volume=config.basin_volume_m3 / config.basin_segments,
                source_params={
                    CHLORINE_DEMAND_TAU: jnp.asarray(config.demand_tau_h),
                    CHLORINE_BULK_DECAY_RATE: jnp.asarray(config.bulk_decay_rate_per_h),
                },
            ),
            {"dose": "dose"} if index == 0 else {},
            policy=finite_only_policy(),
        )
    edges = tuple(
        (Port(f"segment_{index}", "out"), Port(f"segment_{index + 1}", "in"))
        for index in range(config.basin_segments - 1)
    )
    flowsheet = build_flowsheet(
        nodes,
        edges,
        {"influent": Port("segment_0", "in")},
        {"effluent": Port(f"segment_{config.basin_segments - 1}", "out")},
    )
    controller_config = config.controller
    actions = (
        (ActionSpec("dose", (), "mg/L as Cl2", config.pump_min_dose, config.pump_max_dose, "actuator.dose"),)
        if config.controller_mode == "direct"
        else (
            ActionSpec(
                "residual_setpoint",
                (),
                "mg/L as Cl2",
                controller_config.setpoint_min,
                controller_config.setpoint_max,
                "loop.chlorine_dose",
            ),
        )
    )
    loops = (
        {
            "chlorine_dose": LoopBinding(
                PIDLoopInstrument(),
                "residual",
                "dose",
                "residual_setpoint",
                "chlorine_loop",
                (),
                "mg/L as Cl2",
            )
        }
        if config.controller_mode == "supervisory"
        else {}
    )
    residual_high = config.residual_range_high
    flow_high = flow_ceiling(config)
    dose_pump = RampLimitedPump()
    instrumentation = Instrumentation(
        sensors={
            "residual": SensorBinding(
                ResponseAnalyzerInstrument(order=1), "effluent.free_chlorine", "residual_sensor", (), "mg/L as Cl2", _residual_read(schema)
            ),
            "flow": SensorBinding(
                FlowMeterInstrument(), "influent.flow", "flow_sensor", (), "m3/h", inlet_flow_read()
            ),
            "realized_dose": SensorBinding(
                PassthroughInstrument(),
                actuator_output_signal("dose"),
                "dose_output",
                (),
                "mg/L as Cl2",
                input_signal_read(actuator_output_signal("dose")),
            ),
        },
        actuators={
            "dose": ActuatorBinding(
                dose_pump,
                "dose",
                "dose_pump",
                (),
                "mg/L as Cl2",
                continuous=dose_pump.continuous_input,
            )
        },
        loops=loops,
        signals={"dose": InputSignalSpec((), "mg/L as Cl2")},
        default_params={
            "residual_sensor": ResponseAnalyzerParams(
                jnp.asarray(config.residual_t90_h),
                jnp.asarray(0.0),
                jnp.asarray(residual_high),
                jnp.asarray(config.residual_noise_std),
                jnp.asarray(config.residual_drift_std_per_sqrt_h),
            ),
            "flow_sensor": FlowMeterParams(
                jnp.asarray(0.0),
                jnp.asarray(flow_high),
                jnp.asarray(config.flow_noise_std),
                jnp.asarray(config.flow_bias),
                jnp.asarray(config.flow_dropout_probability),
            ),
            "dose_pump": RampPumpParams(
                jnp.asarray(config.pump_min_dose),
                jnp.asarray(config.pump_max_dose),
                jnp.asarray(config.pump_max_ramp_rate),
                jnp.asarray(config.controller.feedforward),
            ),
            "dose_output": None,
            **(
                {
                    "chlorine_loop": PIDLoopParams(
                        jnp.asarray(controller_config.kp),
                        jnp.asarray(controller_config.ki),
                        jnp.asarray(controller_config.kd),
                        jnp.asarray(controller_config.feedforward),
                        jnp.asarray(config.pump_min_dose),
                        jnp.asarray(config.pump_max_dose),
                        jnp.asarray(controller_config.mode, dtype=jnp.int32),
                        jnp.asarray(controller_config.local_setpoint),
                    )
                }
                if config.controller_mode == "supervisory"
                else {}
            ),
        },
    )
    component_units = tuple(basis.unit for basis in schema.bases)
    component_low, component_high = _component_bounds(config)
    specs = Interface(
        actions=actions,
        exogenous=(
            ExogenousSpec(
                "influent",
                "influent",
                fields={
                    "flow": FieldSpec((), "m3/h", 0.0, flow_high),
                    "components": FieldSpec((len(schema.names),), component_units, component_low, component_high),
                    "temperature_k": FieldSpec(
                        (), "K", DIURNAL_TEMPERATURE_C + ZERO_CELSIUS, DIURNAL_TEMPERATURE_C + ZERO_CELSIUS
                    ),
                    "pressure_pa": FieldSpec((), "Pa", 101_325.0, 101_325.0),
                },
            ),
        ),
        sensors=(
            SensorSpec("residual", (), "mg/L as Cl2", 0.0, residual_high, "residual"),
            SensorSpec("flow", (), "m3/h", 0.0, flow_high, "flow"),
            SensorSpec("realized_dose", (), "mg/L as Cl2", config.pump_min_dose, config.pump_max_dose, "realized_dose"),
        ),
    )

    def initial_state(model_params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        del model_params, inlets
        return {f"segment_{index}": jnp.zeros((len(schema.names),)) for index in range(config.basin_segments)}

    return bind(
        flowsheet,
        instrumentation,
        specs,
        control_period=config.dt_h,
        substeps=1,
        initial_state=initial_state,
        initial_modes={},
    )


def _residual_read(schema: ComponentSchema):
    chlorine_index = schema.index("free_chlorine")

    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.outlets["effluent"].components[chlorine_index]

    return read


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
