"""Plant binding for the identified H2S scrubber."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.authoring import Action, Equipment, EquipmentPort, Exogenous, Measurement, PIDLoop, Plant
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams
from process_control.instrumentation import (
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)
from process_control.integration_policy import finite_only_policy
from process_control.measurements import ActuatorOutput, DiagnosticReference, input_signal_reference
from process_control.model import BoundModel, Params
from process_control.streams import Stream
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
    STEP_HOURS,
    TIME_FRACTION,
    ScrubberPlantParams,
    ScrubberPlantUnit,
    initial_plant_state,
)
from process_control.units.holdup import HoldupParams
from process_control.units.residual_rate import zero_residual
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.makeup_valve import MakeupValveActuator, MakeupValveController, MakeupValveParams

SCRUBBER = "scrubber"


def build_h2s_scrubber_model(config: H2SScrubberConfig) -> BoundModel:
    node_params = ScrubberPlantParams(
        sump=_sump_params(config),
        liquid=config.liquid,
        contactor=config.contactor,
        caustic_l_per_h_per_rpm=jnp.asarray(config.caustic.flow_l_per_h_per_rpm),
        makeup_position_knots=jnp.asarray(config.makeup.position_knots_pct),
        makeup_flow_knots_l_per_min=jnp.asarray(config.makeup.flow_knots_l_per_min),
        energy_kwh_per_m3=jnp.asarray(config.costs.recirc_kwh_per_m3),
        energy_kwh_per_l_dose=jnp.asarray(config.costs.pump_kwh_per_l),
        residuals=tuple(zero_residual(rate) for rate in config.residuals),
    )
    scrubber = Equipment(
        SCRUBBER, ScrubberPlantUnit(config.sulfate_fraction, config.residuals), node_params, finite_only_policy(), _inputs(config)
    )

    def initial_state(params: Params, _inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        node = params.nodes[SCRUBBER]
        if not isinstance(node, ScrubberPlantParams):
            raise TypeError("scrubber node parameters must be ScrubberPlantParams")
        sump = node.sump
        if sump.geometry is None:
            raise ValueError("scrubber sump requires level geometry")
        return {
            SCRUBBER: initial_plant_state(
                sump.geometry.volume_m3(config.sump.nominal_level_m),
                jnp.asarray(config.sump.initial_temperature_c),
                config.sulfate_fraction,
                jnp.asarray(config.sump.initial_free_chlorine_mol_per_m3),
                jnp.asarray(config.sump.initial_chloride_mol_per_m3),
                jnp.asarray(config.sump.initial_excess_base_mol_per_m3),
                node.reserve.fraction,
            )
        }

    plant = Plant(
        (scrubber,),
        (),
        {},
        {"overflow": _port("overflow"), "recirculation": _port("recirculation")},
        _measurements(config),
    )
    return plant.bind((config.dt, "h"), 16, initial_state)


def _sump_params(config: H2SScrubberConfig) -> HoldupParams:
    from process_control.units.h2s_scrubber.sump import sump_params

    return sump_params(
        config.sump.level_min_m,
        config.sump.geometry,
        config.sump.overflow_crest_m,
        config.sump.overflow_pipe_diameter_m,
        config.sump.overflow_discharge_coefficient,
    )


def _inputs(config: H2SScrubberConfig) -> dict[str, Action | Exogenous | PIDLoop]:
    """The scrubber's boundary signals and loops, declared in the interface's exogenous order."""
    modes = config.loop_modes
    ph = config.caustic
    orp = config.bleach
    makeup = config.makeup
    operation = {
        CAUSTIC_ACTIVE: Exogenous("caustic_active", "fraction", 0.0, 1.0),
        CAUSTIC_DEVICE: Exogenous("caustic_device", "dimensionless", 0.0, 1.0),
        BLEACH_ACTIVE: Exogenous("bleach_active", "fraction", 0.0, 1.0),
        BLEACH_DEVICE: Exogenous("bleach_device", "dimensionless", 0.0, 1.0),
        BLEACH_PUMP_FLOW_RATES: Exogenous("bleach_pump_flow_rates", "L/h/rpm", (0.0, 0.0), (10.0, 10.0), shape=(2,)),
        CAUSTIC_MODE: Exogenous("caustic_mode", "dimensionless", 0.0, 100.0),
        CAUSTIC_SETPOINT_WEIGHT: Exogenous("caustic_setpoint_weight", "dimensionless", 0.0, 3.0),
        CAUSTIC_LOCAL_SETPOINT: Exogenous("caustic_local_setpoint", "pH", 0.0, 14.0),
        CAUSTIC_MANUAL_OUTPUT: Exogenous("caustic_manual_output", "rpm", 0.0, 125.0),
        BLEACH_MODE: Exogenous("bleach_mode", "dimensionless", 0.0, 100.0),
        BLEACH_LOCAL_SETPOINT: Exogenous("bleach_local_setpoint", "mV", -1000.0, 1000.0),
        BLEACH_MANUAL_OUTPUT: Exogenous("bleach_manual_output", "rpm", 0.0, 125.0),
        MAKEUP_MODE: Exogenous("makeup_mode", "dimensionless", 0.0, 100.0),
        MAKEUP_LOCAL_SETPOINT: Exogenous("makeup_local_setpoint", "L/min", 0.0, config.makeup.flow_max_l_per_min),
        MAKEUP_MANUAL_OUTPUT: Exogenous("makeup_manual_output", "%", 0.0, 100.0),
    }
    caustic = PIDLoop(
        "caustic", "ph", "rpm", _pi_params(ph.controller, modes), RampLimitedPump(),
        _ramp_params(ph.controller.output_min, ph.controller.output_max, ph.max_ramp, ph.controller.ff, ph.stop_rpm),
        Action("ph_setpoint", "pH", ph.setpoint.low, ph.setpoint.high),
        PIDLoopInstrument(modes),
        {
            "mode": operation[CAUSTIC_MODE],
            "local_setpoint": operation[CAUSTIC_LOCAL_SETPOINT],
            "manual_output": operation[CAUSTIC_MANUAL_OUTPUT],
            "setpoint_weight": operation[CAUSTIC_SETPOINT_WEIGHT],
        },
        active=operation[CAUSTIC_ACTIVE],
    )
    bleach = PIDLoop(
        "bleach", "orp", "rpm", _pi_params(orp.controller, modes), RampLimitedPump(),
        _ramp_params(orp.controller.output_min, orp.controller.output_max, orp.max_ramp, orp.controller.ff, orp.stop_rpm),
        Action("orp_setpoint", "mV", orp.setpoint.low, orp.setpoint.high),
        PIDLoopInstrument(modes),
        {
            "mode": operation[BLEACH_MODE],
            "local_setpoint": operation[BLEACH_LOCAL_SETPOINT],
            "manual_output": operation[BLEACH_MANUAL_OUTPUT],
        },
        active=operation[BLEACH_ACTIVE],
    )
    makeup_loop = PIDLoop(
        "makeup", "makeup_flow", "%", _pi_params(makeup.controller, modes), RampLimitedPump(),
        _ramp_params(makeup.controller.output_min, makeup.controller.output_max, makeup.max_ramp, makeup.controller.ff),
        Action("makeup_setpoint", "L/min", makeup.setpoint.low, makeup.setpoint.high),
        PIDLoopInstrument(modes),
        {
            "mode": operation[MAKEUP_MODE],
            "local_setpoint": operation[MAKEUP_LOCAL_SETPOINT],
            "manual_output": operation[MAKEUP_MANUAL_OUTPUT],
        },
    )
    # The valve's controller and actuator read the same thresholds and initial position, so both carry a copy.
    valve = MakeupValveParams(
        jnp.asarray(makeup.close_level_mm),
        jnp.asarray(makeup.reopen_level_mm),
        jnp.asarray(config.sump.nominal_level_m * 1000.0 >= makeup.close_level_mm),
    )
    makeup_valve = PIDLoop(
        "makeup_valve", "level", "fraction", valve, MakeupValveActuator(), valve, controller=MakeupValveController()
    )
    return {
        RECIRC_FLOW: Exogenous("recirc_flow", "m3/h", 0.0, max(100.0, config.recirc_flow)),
        CAUSTIC_FLOW: caustic,
        BLEACH_FLOW: bleach,
        MAKEUP_FLOW: makeup_loop,
        MAKEUP_VALVE_OPEN: makeup_valve,
        **operation,
        GAS_FLOW: Exogenous("gas_flow", "m3/h", 0.0, config.gas_source.max_gas_flow),
        INLET_H2S: Exogenous("inlet_h2s", "ppmv", 0.0, 100_000.0),
        GAS_TEMPERATURE: Exogenous("gas_temperature", "degC", -50.0, 100.0),
        INLET_CO2: Exogenous("inlet_co2", "ppmv", 0.0, 100_000.0),
        MAKEUP_ALKALINITY: Exogenous("makeup_alkalinity", "mol/m3", 0.0, 10_000.0),
        CONTACTOR_SCALE: Exogenous("contactor_scale", "dimensionless", 0.0, 100.0),
        STEP_HOURS: Exogenous("step_hours", "h", config.dt, config.dt),
        TIME_FRACTION: Exogenous("time_fraction", "fraction", 0.0, 1.0),
    }


def _measurements(config: H2SScrubberConfig) -> tuple[Measurement, ...]:
    ph = config.caustic
    orp = config.bleach
    analyzer = ResponseAnalyzerInstrument(noise_period_h=config.dt)
    return (
        Measurement("true_ph", _diagnostic("ph", "pH"), "pH", 0.0, 14.0),
        Measurement("true_orp", _diagnostic("orp", "mV"), "mV", -1000.0, 1000.0),
        Measurement("ph", _diagnostic("ph", "pH"), "pH", 0.0, 14.0, analyzer, _response_params(ph.sensor_t90, ph.sensor_noise, 14.0)),
        Measurement(
            "orp", _diagnostic("orp", "mV"), "mV", -1000.0, 1000.0, analyzer, _response_params(orp.sensor_t90, orp.sensor_noise, 1000.0)
        ),
        Measurement(
            "outlet_h2s", _diagnostic("outlet_h2s", "ppmv"), "ppmv", 0.0, config.analyzers.outlet_max_ppm, analyzer,
            _analyzer_params(config.analyzers.outlet_min_ppm, config.analyzers.outlet_max_ppm),
        ),
        Measurement(
            "inlet_h2s", input_signal_reference(_signal(INLET_H2S)), "ppmv", 0.0, config.analyzers.inlet_max_ppm, analyzer,
            _analyzer_params(config.analyzers.inlet_min_ppm, config.analyzers.inlet_max_ppm),
        ),
        Measurement("gas_flow", input_signal_reference(_signal(GAS_FLOW)), "m3/h", 0.0, config.gas_source.max_gas_flow),
        Measurement("removal", _diagnostic("removal_efficiency", "fraction"), "fraction", 0.0, 1.0),
        Measurement("level", _diagnostic("level_m", "m"), "m", 0.0, config.sump.level_max_m),
        Measurement("caustic_flow", _diagnostic("caustic_flow_l_h", "L/h"), "L/h", 0.0, 1000.0),
        Measurement("bleach_flow", _diagnostic("bleach_flow_l_h", "L/h"), "L/h", 0.0, 1000.0),
        Measurement("makeup_flow", _diagnostic("makeup_flow_l_min", "L/min"), "L/min", 0.0, config.makeup.flow_max_l_per_min),
        Measurement("caustic_volume_total", _diagnostic("caustic_volume_l", "L"), "L", 0.0, 1.0e12),
        Measurement("bleach_volume_total", _diagnostic("bleach_volume_l", "L"), "L", 0.0, 1.0e12),
        Measurement("makeup_volume_total", _diagnostic("makeup_volume_l", "L"), "L", 0.0, 1.0e12),
        Measurement("energy_total", _diagnostic("energy_kwh", "kWh"), "kWh", 0.0, 1.0e12),
        Measurement("sump_temperature", _diagnostic("sump_temperature_c", "degC"), "degC", -50.0, 100.0),
        Measurement("caustic_pump", ActuatorOutput(_signal(CAUSTIC_FLOW)), "rpm", 0.0, 125.0),
        Measurement("bleach_pump", ActuatorOutput(_signal(BLEACH_FLOW)), "rpm", 0.0, 125.0),
        Measurement("time_fraction", input_signal_reference(_signal(TIME_FRACTION)), "fraction", 0.0, 1.0),
    )


def _port(port: str) -> EquipmentPort:
    return EquipmentPort(SCRUBBER, port)


def _signal(port: str) -> str:
    return f"{SCRUBBER}.{port}"


def _diagnostic(name: str, unit: str) -> DiagnosticReference:
    return DiagnosticReference(SCRUBBER, name, unit)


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


def _pi_params(controller: PIControllerParams, modes: LoopModeCodes) -> PIDLoopParams:
    return PIDLoopParams(
        jnp.asarray(controller.kp), jnp.asarray(controller.ki), jnp.asarray(0.0), jnp.asarray(controller.ff),
        jnp.asarray(controller.output_min), jnp.asarray(controller.output_max),
        jnp.asarray(modes.remote), jnp.asarray(controller.ff),
        setpoint_weight=jnp.asarray(controller.setpoint_weight),
    )
