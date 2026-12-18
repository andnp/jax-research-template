"""Flowsheet binding for the identified H2S scrubber."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.instrumentation import (
    ActuatorBinding,
    InputSignalSpec,
    Instrumentation,
    LoopBinding,
    PassthroughInstrument,
    PILevelLoop,
    PILevelLoopParams,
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
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.plant import (
    BLEACH_ACTIVE,
    BLEACH_DEVICE,
    BLEACH_FLOW,
    BLEACH_LOCAL_SETPOINT,
    BLEACH_MANUAL_OUTPUT,
    BLEACH_MODE,
    BLEACH_PUMP_FLOW_RATES,
    CAUSTIC_ACTIVE,
    CAUSTIC_DEVICE,
    CAUSTIC_FLOW,
    CAUSTIC_LOCAL_SETPOINT,
    CAUSTIC_MANUAL_OUTPUT,
    CAUSTIC_MODE,
    CAUSTIC_SETPOINT_WEIGHT,
    CONTACTOR_SCALE,
    GAS_FLOW,
    GAS_TEMPERATURE,
    INLET_CO2,
    INLET_H2S,
    MAKEUP_ALKALINITY,
    MAKEUP_FLOW,
    MAKEUP_LOCAL_SETPOINT,
    MAKEUP_MANUAL_OUTPUT,
    MAKEUP_MODE,
    MAKEUP_VALVE_OPEN,
    RECIRC_FLOW,
    STEP_COLUMN,
    STEP_HOURS,
    TIME_FRACTION,
    ScrubberPlantParams,
    ScrubberPlantUnit,
    initial_plant_state,
)
from process_control.units.holdup import HoldupParams
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.makeup_valve import MakeupValveActuator, MakeupValveController, MakeupValveParams


def build_h2s_scrubber_model(config: H2SScrubberConfig) -> BoundModel:
    unit = ScrubberPlantUnit(config.sulfate_fraction)
    node_params = ScrubberPlantParams(
        sump=_sump_params(config),
        liquid=config.liquid,
        contactor=config.contactor,
        caustic_l_per_h_per_rpm=jnp.asarray(config.caustic.flow_l_per_h_per_rpm),
        makeup_position_knots=jnp.asarray(config.makeup.position_knots_pct),
        makeup_flow_knots_l_per_min=jnp.asarray(config.makeup.flow_knots_l_per_min),
        energy_kwh_per_m3=jnp.asarray(config.costs.recirc_kwh_per_m3),
        energy_kwh_per_l_dose=jnp.asarray(config.costs.pump_kwh_per_l),
    )
    routes = {
        RECIRC_FLOW: RECIRC_FLOW,
        CAUSTIC_FLOW: CAUSTIC_FLOW,
        BLEACH_FLOW: BLEACH_FLOW,
        CAUSTIC_ACTIVE: CAUSTIC_ACTIVE,
        CAUSTIC_DEVICE: CAUSTIC_DEVICE,
        BLEACH_ACTIVE: BLEACH_ACTIVE,
        BLEACH_DEVICE: BLEACH_DEVICE,
        BLEACH_PUMP_FLOW_RATES: BLEACH_PUMP_FLOW_RATES,
        MAKEUP_FLOW: MAKEUP_FLOW,
        MAKEUP_VALVE_OPEN: MAKEUP_VALVE_OPEN,
        GAS_FLOW: GAS_FLOW,
        INLET_H2S: INLET_H2S,
        GAS_TEMPERATURE: GAS_TEMPERATURE,
        INLET_CO2: INLET_CO2,
        MAKEUP_ALKALINITY: MAKEUP_ALKALINITY,
        CONTACTOR_SCALE: CONTACTOR_SCALE,
        STEP_HOURS: STEP_HOURS,
        STEP_COLUMN: STEP_COLUMN,
        TIME_FRACTION: TIME_FRACTION,
        CAUSTIC_MODE: CAUSTIC_MODE,
        CAUSTIC_SETPOINT_WEIGHT: CAUSTIC_SETPOINT_WEIGHT,
        CAUSTIC_LOCAL_SETPOINT: CAUSTIC_LOCAL_SETPOINT,
        CAUSTIC_MANUAL_OUTPUT: CAUSTIC_MANUAL_OUTPUT,
        BLEACH_MODE: BLEACH_MODE,
        BLEACH_LOCAL_SETPOINT: BLEACH_LOCAL_SETPOINT,
        BLEACH_MANUAL_OUTPUT: BLEACH_MANUAL_OUTPUT,
        MAKEUP_MODE: MAKEUP_MODE,
        MAKEUP_LOCAL_SETPOINT: MAKEUP_LOCAL_SETPOINT,
        MAKEUP_MANUAL_OUTPUT: MAKEUP_MANUAL_OUTPUT,
    }
    flowsheet = build_flowsheet(
        {
            "scrubber": Node(
                unit,
                node_params,
                routes,
                step_sampler=unit,
                sampled_inputs=(STEP_COLUMN,),
                policy=finite_only_policy(),
            )
        },
        (),
        {},
        {"overflow": Port("scrubber", "overflow"), "recirculation": Port("scrubber", "recirculation")},
    )
    instrumentation = _instrumentation(config)
    interface = _interface(config)

    def initial_state(params: Params, _inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        node = params.nodes["scrubber"]
        if not isinstance(node, ScrubberPlantParams):
            raise TypeError("scrubber node parameters must be ScrubberPlantParams")
        sump = node.sump
        if sump.geometry is None:
            raise ValueError("scrubber sump requires level geometry")
        return {
            "scrubber": initial_plant_state(
                sump.geometry.volume_m3(config.sump.nominal_level_m),
                jnp.asarray(config.sump.initial_temperature_c),
                config.sulfate_fraction,
                jnp.asarray(config.sump.initial_free_chlorine_mol_per_m3),
                jnp.asarray(config.sump.initial_chloride_mol_per_m3),
                jnp.asarray(config.sump.initial_excess_base_mol_per_m3),
            )
        }

    return bind(
        flowsheet,
        instrumentation,
        interface,
        control_period=config.dt,
        substeps=16,
        initial_state=initial_state,
        initial_modes={},
        integrator="rk4",
    )


def _sump_params(config: H2SScrubberConfig) -> HoldupParams:
    from process_control.units.h2s_scrubber.sump import sump_params

    return sump_params(
        config.sump.level_min_m,
        config.sump.geometry,
        config.sump.overflow_crest_m,
        config.sump.overflow_pipe_diameter_m,
        config.sump.overflow_discharge_coefficient,
    )


def _instrumentation(config: H2SScrubberConfig) -> Instrumentation:
    modes = config.loop_modes
    ph = config.caustic
    orp = config.bleach
    makeup = config.makeup
    sensors = {
        "true_ph": SensorBinding(
            PassthroughInstrument(), "scrubber.ph", "true_ph_sensor", (), "pH", _diagnostic_read("ph"),
        ),
        "true_orp": SensorBinding(
            PassthroughInstrument(), "scrubber.orp", "true_orp_sensor", (), "mV", _diagnostic_read("orp"),
        ),
        "ph": SensorBinding(
            ResponseAnalyzerInstrument(noise_period_h=config.dt), "scrubber.ph", "ph_sensor", (), "pH",
            _diagnostic_read("ph"),
        ),
        "orp": SensorBinding(
            ResponseAnalyzerInstrument(noise_period_h=config.dt), "scrubber.orp", "orp_sensor", (), "mV",
            _diagnostic_read("orp"),
        ),
        "outlet_h2s": SensorBinding(
            ResponseAnalyzerInstrument(noise_period_h=config.dt), "scrubber.outlet_h2s", "outlet_h2s_sensor", (), "ppmv",
            _diagnostic_read("outlet_h2s"),
        ),
        "inlet_h2s": SensorBinding(
            ResponseAnalyzerInstrument(noise_period_h=config.dt), INLET_H2S, "inlet_h2s_sensor", (), "ppmv",
            input_signal_read(INLET_H2S),
        ),
        "gas_flow": SensorBinding(
            PassthroughInstrument(), GAS_FLOW, "gas_flow_sensor", (), "m3/h", input_signal_read(GAS_FLOW),
        ),
        "removal": SensorBinding(
            PassthroughInstrument(), "scrubber.removal_efficiency", "removal_sensor", (), "fraction",
            _diagnostic_read("removal_efficiency"),
        ),
        "level": SensorBinding(
            PassthroughInstrument(), "scrubber.level_m", "level_sensor", (), "m", _diagnostic_read("level_m"),
        ),
        "caustic_flow": SensorBinding(
            PassthroughInstrument(), "scrubber.caustic_flow_l_h", "caustic_flow_sensor", (), "L/h",
            _diagnostic_read("caustic_flow_l_h"),
        ),
        "bleach_flow": SensorBinding(
            PassthroughInstrument(), "scrubber.bleach_flow_l_h", "bleach_flow_sensor", (), "L/h",
            _diagnostic_read("bleach_flow_l_h"),
        ),
        "makeup_flow": SensorBinding(
            PassthroughInstrument(), "scrubber.makeup_flow_l_min", "makeup_flow_sensor", (), "L/min",
            _diagnostic_read("makeup_flow_l_min"),
        ),
        "caustic_volume_total": SensorBinding(
            PassthroughInstrument(), "scrubber.caustic_volume_l", "caustic_volume_total_sensor", (), "L",
            _diagnostic_read("caustic_volume_l"),
        ),
        "bleach_volume_total": SensorBinding(
            PassthroughInstrument(), "scrubber.bleach_volume_l", "bleach_volume_total_sensor", (), "L",
            _diagnostic_read("bleach_volume_l"),
        ),
        "makeup_volume_total": SensorBinding(
            PassthroughInstrument(), "scrubber.makeup_volume_l", "makeup_volume_total_sensor", (), "L",
            _diagnostic_read("makeup_volume_l"),
        ),
        "energy_total": SensorBinding(
            PassthroughInstrument(), "scrubber.energy_kwh", "energy_total_sensor", (), "kWh",
            _diagnostic_read("energy_kwh"),
        ),
        "sump_temperature": SensorBinding(
            PassthroughInstrument(), "scrubber.sump_temperature_c", "sump_temperature_sensor", (), "degC",
            _diagnostic_read("sump_temperature_c"),
        ),
        "caustic_pump": SensorBinding(
            PassthroughInstrument(), actuator_output_signal("caustic"), "caustic_pump_sensor", (), "rpm",
            _actuator_read("caustic"),
        ),
        "bleach_pump": SensorBinding(
            PassthroughInstrument(), actuator_output_signal("bleach"), "bleach_pump_sensor", (), "rpm",
            _actuator_read("bleach"),
        ),
        "time_fraction": SensorBinding(
            PassthroughInstrument(), TIME_FRACTION, "time_fraction_sensor", (), "fraction",
            input_signal_read(TIME_FRACTION),
        ),
    }
    caustic_pump = RampLimitedPump()
    bleach_pump = RampLimitedPump()
    makeup_pump = RampLimitedPump()
    actuators = {
        "caustic": ActuatorBinding(
            caustic_pump,
            CAUSTIC_FLOW,
            "caustic_actuator",
            (),
            "rpm",
            active_signal=CAUSTIC_ACTIVE,
            continuous=caustic_pump.continuous_input,
        ),
        "bleach": ActuatorBinding(
            bleach_pump,
            BLEACH_FLOW,
            "bleach_actuator",
            (),
            "rpm",
            active_signal=BLEACH_ACTIVE,
            continuous=bleach_pump.continuous_input,
        ),
        "makeup": ActuatorBinding(
            makeup_pump,
            MAKEUP_FLOW,
            "makeup_actuator",
            (),
            "%",
            continuous=makeup_pump.continuous_input,
        ),
        "makeup_valve": ActuatorBinding(
            MakeupValveActuator(), MAKEUP_VALVE_OPEN, "makeup_valve", (), "fraction",
        ),
    }
    loops = {
        "caustic": LoopBinding(
            PILevelLoop(modes), "ph", "caustic", "ph_setpoint", "caustic_loop", (), "pH",
            param_signals={
                "mode": CAUSTIC_MODE,
                "local_setpoint": CAUSTIC_LOCAL_SETPOINT,
                "manual_output": CAUSTIC_MANUAL_OUTPUT,
                "setpoint_weight": CAUSTIC_SETPOINT_WEIGHT,
            },
        ),
        "bleach": LoopBinding(
            PILevelLoop(modes), "orp", "bleach", "orp_setpoint", "bleach_loop", (), "mV",
            param_signals={
                "mode": BLEACH_MODE,
                "local_setpoint": BLEACH_LOCAL_SETPOINT,
                "manual_output": BLEACH_MANUAL_OUTPUT,
            },
        ),
        "makeup": LoopBinding(
            PILevelLoop(modes), "makeup_flow", "makeup", "makeup_setpoint", "makeup_loop", (), "L/min",
            param_signals={
                "mode": MAKEUP_MODE,
                "local_setpoint": MAKEUP_LOCAL_SETPOINT,
                "manual_output": MAKEUP_MANUAL_OUTPUT,
            },
        ),
        "makeup_valve": LoopBinding(
            MakeupValveController(), "level", "makeup_valve", None, "makeup_valve", (), "m",
        ),
    }
    signals = {
        RECIRC_FLOW: InputSignalSpec((), "m3/h"),
        CAUSTIC_ACTIVE: InputSignalSpec((), "fraction"),
        CAUSTIC_DEVICE: InputSignalSpec((), "dimensionless"),
        BLEACH_ACTIVE: InputSignalSpec((), "fraction"),
        BLEACH_DEVICE: InputSignalSpec((), "dimensionless"),
        BLEACH_PUMP_FLOW_RATES: InputSignalSpec((2,), "L/h/rpm"),
        GAS_FLOW: InputSignalSpec((), "m3/h"),
        INLET_H2S: InputSignalSpec((), "ppmv"),
        GAS_TEMPERATURE: InputSignalSpec((), "degC"),
        INLET_CO2: InputSignalSpec((), "ppmv"),
        MAKEUP_ALKALINITY: InputSignalSpec((), "mol/m3"),
        CONTACTOR_SCALE: InputSignalSpec((), "dimensionless"),
        STEP_HOURS: InputSignalSpec((), "h"),
        TIME_FRACTION: InputSignalSpec((), "fraction"),
        CAUSTIC_MODE: InputSignalSpec((), "dimensionless"),
        CAUSTIC_SETPOINT_WEIGHT: InputSignalSpec((), "dimensionless"),
        CAUSTIC_LOCAL_SETPOINT: InputSignalSpec((), "pH"),
        CAUSTIC_MANUAL_OUTPUT: InputSignalSpec((), "rpm"),
        BLEACH_MODE: InputSignalSpec((), "dimensionless"),
        BLEACH_LOCAL_SETPOINT: InputSignalSpec((), "mV"),
        BLEACH_MANUAL_OUTPUT: InputSignalSpec((), "rpm"),
        MAKEUP_MODE: InputSignalSpec((), "dimensionless"),
        MAKEUP_LOCAL_SETPOINT: InputSignalSpec((), "L/min"),
        MAKEUP_MANUAL_OUTPUT: InputSignalSpec((), "%"),
        MAKEUP_VALVE_OPEN: InputSignalSpec((), "fraction"),
        STEP_COLUMN: InputSignalSpec(
            (len(LIQUID_SCHEMA.names) + 6,),
            ("pH", "mV", "ppmv", "fraction", *("mol/h",) * len(LIQUID_SCHEMA.names), "mol/h", "dimensionless"),
        ),
        **{binding.signal: InputSignalSpec(binding.shape, binding.command_unit) for binding in actuators.values()},
    }
    default_params = {
        "ph_sensor": _response_params(ph.sensor_t90, ph.sensor_noise, 14.0),
        "orp_sensor": _response_params(orp.sensor_t90, orp.sensor_noise, 1000.0),
        "inlet_h2s_sensor": _analyzer_params(config.analyzers.inlet_min_ppm, config.analyzers.inlet_max_ppm),
        "outlet_h2s_sensor": _analyzer_params(config.analyzers.outlet_min_ppm, config.analyzers.outlet_max_ppm),
        **{f"{name}_sensor": None for name in (
            "true_ph", "true_orp", "gas_flow", "removal", "level", "caustic_flow", "bleach_flow",
            "makeup_flow", "sump_temperature", "caustic_pump", "bleach_pump", "time_fraction",
            "caustic_volume_total", "bleach_volume_total", "makeup_volume_total", "energy_total",
        )},
        "caustic_actuator": _ramp_params(
            ph.controller.output_min, ph.controller.output_max, ph.max_ramp, ph.controller.ff, ph.stop_rpm,
        ),
        "bleach_actuator": _ramp_params(
            orp.controller.output_min, orp.controller.output_max, orp.max_ramp, orp.controller.ff, orp.stop_rpm,
        ),
        "makeup_actuator": _ramp_params(makeup.controller.output_min, makeup.controller.output_max, makeup.max_ramp, makeup.controller.ff),
        "caustic_loop": _pi_params(ph.controller, modes),
        "bleach_loop": _pi_params(orp.controller, modes),
        "makeup_loop": _pi_params(makeup.controller, modes),
        "makeup_valve": MakeupValveParams(
            jnp.asarray(makeup.close_level_mm),
            jnp.asarray(makeup.reopen_level_mm),
            jnp.asarray(config.sump.nominal_level_m * 1000.0 >= makeup.close_level_mm),
        ),
    }
    return Instrumentation(sensors, actuators, loops, signals, default_params)


def _interface(config: H2SScrubberConfig) -> Interface:
    action_specs = (
        ActionSpec("ph_setpoint", (), "pH", config.caustic.setpoint.low, config.caustic.setpoint.high, "loop.caustic"),
        ActionSpec("orp_setpoint", (), "mV", config.bleach.setpoint.low, config.bleach.setpoint.high, "loop.bleach"),
        ActionSpec("makeup_setpoint", (), "L/min", config.makeup.setpoint.low, config.makeup.setpoint.high, "loop.makeup"),
    )
    exogenous_specs = (
        ExogenousSpec("recirc_flow", RECIRC_FLOW, (), "m3/h", 0.0, max(100.0, config.recirc_flow)),
        ExogenousSpec("caustic_active", CAUSTIC_ACTIVE, (), "fraction", 0.0, 1.0),
        ExogenousSpec("caustic_device", CAUSTIC_DEVICE, (), "dimensionless", 0.0, 1.0),
        ExogenousSpec("bleach_active", BLEACH_ACTIVE, (), "fraction", 0.0, 1.0),
        ExogenousSpec("bleach_device", BLEACH_DEVICE, (), "dimensionless", 0.0, 1.0),
        ExogenousSpec("bleach_pump_flow_rates", BLEACH_PUMP_FLOW_RATES, (2,), "L/h/rpm", (0.0, 0.0), (10.0, 10.0)),
        ExogenousSpec("caustic_mode", CAUSTIC_MODE, (), "dimensionless", 0.0, 100.0),
        ExogenousSpec("caustic_setpoint_weight", CAUSTIC_SETPOINT_WEIGHT, (), "dimensionless", 0.0, 3.0),
        ExogenousSpec("caustic_local_setpoint", CAUSTIC_LOCAL_SETPOINT, (), "pH", 0.0, 14.0),
        ExogenousSpec("caustic_manual_output", CAUSTIC_MANUAL_OUTPUT, (), "rpm", 0.0, 125.0),
        ExogenousSpec("bleach_mode", BLEACH_MODE, (), "dimensionless", 0.0, 100.0),
        ExogenousSpec("bleach_local_setpoint", BLEACH_LOCAL_SETPOINT, (), "mV", -1000.0, 1000.0),
        ExogenousSpec("bleach_manual_output", BLEACH_MANUAL_OUTPUT, (), "rpm", 0.0, 125.0),
        ExogenousSpec("makeup_mode", MAKEUP_MODE, (), "dimensionless", 0.0, 100.0),
        ExogenousSpec("makeup_local_setpoint", MAKEUP_LOCAL_SETPOINT, (), "L/min", 0.0, config.makeup.flow_max_l_per_min),
        ExogenousSpec("makeup_manual_output", MAKEUP_MANUAL_OUTPUT, (), "%", 0.0, 100.0),
        ExogenousSpec("gas_flow", GAS_FLOW, (), "m3/h", 0.0, config.gas_source.max_gas_flow),
        ExogenousSpec("inlet_h2s", INLET_H2S, (), "ppmv", 0.0, 100_000.0),
        ExogenousSpec("gas_temperature", GAS_TEMPERATURE, (), "degC", -50.0, 100.0),
        ExogenousSpec("inlet_co2", INLET_CO2, (), "ppmv", 0.0, 100_000.0),
        ExogenousSpec("makeup_alkalinity", MAKEUP_ALKALINITY, (), "mol/m3", 0.0, 10_000.0),
        ExogenousSpec("contactor_scale", CONTACTOR_SCALE, (), "dimensionless", 0.0, 100.0),
        ExogenousSpec("step_hours", STEP_HOURS, (), "h", config.dt, config.dt),
        ExogenousSpec("time_fraction", TIME_FRACTION, (), "fraction", 0.0, 1.0),
    )
    sensor_specs = tuple(
        SensorSpec(name, (), unit, low, high, name)
        for name, unit, low, high in (
            ("true_ph", "pH", 0.0, 14.0), ("true_orp", "mV", -1000.0, 1000.0),
            ("ph", "pH", 0.0, 14.0), ("orp", "mV", -1000.0, 1000.0),
            ("outlet_h2s", "ppmv", 0.0, config.analyzers.outlet_max_ppm),
            ("inlet_h2s", "ppmv", 0.0, config.analyzers.inlet_max_ppm),
            ("gas_flow", "m3/h", 0.0, config.gas_source.max_gas_flow),
            ("removal", "fraction", 0.0, 1.0), ("level", "m", 0.0, config.sump.level_max_m),
            ("caustic_flow", "L/h", 0.0, 1000.0), ("bleach_flow", "L/h", 0.0, 1000.0),
            ("makeup_flow", "L/min", 0.0, config.makeup.flow_max_l_per_min),
            ("caustic_volume_total", "L", 0.0, 1.0e12),
            ("bleach_volume_total", "L", 0.0, 1.0e12),
            ("makeup_volume_total", "L", 0.0, 1.0e12),
            ("energy_total", "kWh", 0.0, 1.0e12),
            ("sump_temperature", "degC", -50.0, 100.0), ("caustic_pump", "rpm", 0.0, 125.0),
            ("bleach_pump", "rpm", 0.0, 125.0), ("time_fraction", "fraction", 0.0, 1.0),
        )
    )
    return Interface(action_specs, exogenous_specs, sensor_specs)


def _diagnostic_read(name: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, inputs
        return report.diagnostics[("scrubber", name)]

    return read


def _actuator_read(name: str):
    def read(
        plant: Mapping[str, object],
        inlets: Mapping[str, object],
        inputs: Mapping[str, jax.Array],
        report: FlowsheetReport,
    ) -> jax.Array:
        del plant, inlets, report
        return inputs[actuator_output_signal(name)]

    return read


def _response_params(t90: float, noise_std: float, high: float) -> ResponseAnalyzerParams:
    return ResponseAnalyzerParams(jnp.asarray(t90), jnp.asarray(-1000.0), jnp.asarray(high), jnp.asarray(noise_std), jnp.asarray(0.0))


def _analyzer_params(low: float, high: float) -> ResponseAnalyzerParams:
    return ResponseAnalyzerParams(jnp.asarray(0.0), jnp.asarray(low), jnp.asarray(high), jnp.asarray(0.0), jnp.asarray(0.0))


def _ramp_params(
    low: float | jax.Array, high: float | jax.Array, ramp: float, initial: float | jax.Array, stop_output: float = 0.0
) -> RampPumpParams:
    return RampPumpParams(
        jnp.asarray(low), jnp.asarray(high), jnp.asarray(ramp), jnp.asarray(initial), jnp.asarray(stop_output)
    )


def _pi_params(controller: PIControllerParams, modes: LoopModeCodes) -> PILevelLoopParams:
    return PILevelLoopParams(
        jnp.asarray(controller.kp), jnp.asarray(controller.ki), jnp.asarray(controller.ff),
        jnp.asarray(controller.output_min), jnp.asarray(controller.output_max),
        jnp.asarray(modes.remote), jnp.asarray(controller.ff),
        setpoint_weight=jnp.asarray(controller.setpoint_weight),
    )
