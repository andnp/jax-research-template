from collections.abc import Callable
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.dosing_system import DosingSystemParams, DosingSystemState
from process_control.actuators.dosing_system import actuate as dosing_actuate
from process_control.actuators.dosing_system import reset as dosing_reset
from process_control.actuators.dosing_system import sense as dosing_sense
from process_control.control_slots.action_space import ActionSpace
from process_control.control_slots.evaluation import ControlSlotsState, Drive, initial_state, latch_open_actions, step_controls
from process_control.control_slots.loop import Loop, PIControllerAdapter, PIDControllerAdapter
from process_control.control_slots.sources import Fixed, Open
from process_control.controllers.derivative import DerivativeState
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, integral_limit
from process_control.controllers.pi_controller import step_with_diagnostics as pi_step
from process_control.controllers.pid_controller import PIDControllerParams, PIDControllerState
from process_control.controllers.pid_controller import step_with_diagnostics as pid_step
from process_control.disturbances.events import (
    DisturbanceEvent,
    DisturbanceSchedule,
    add_event,
    apply_active,
    create_empty,
    validate_disturbance_events,
)
from process_control.scenarios.diurnal_source import DiurnalSourceParams, DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as source_reset
from process_control.scenarios.diurnal_source import step as source_step
from process_control.sensors.flow_sensor import FlowSensorParams, FlowSensorState
from process_control.sensors.flow_sensor import reset as flow_sensor_reset
from process_control.sensors.flow_sensor import step as flow_sensor_step
from process_control.signal_bus import SignalBus
from process_control.units.chlorine_doser import ChlorineDoserState
from process_control.units.chlorine_doser import step as doser_step
from process_control.units.contact_basin import ContactBasinParams, ContactBasinState
from process_control.units.contact_basin import reset as basin_reset
from process_control.units.contact_basin import step as basin_step


@jax_dataclass
class PlantState:
    step_count: jax.Array
    source_state: DiurnalSourceState
    basin_state: ContactBasinState
    flow_sensor_state: FlowSensorState
    dosing_loop: DosingSystemState
    controls: ControlSlotsState
    last_dose: jax.Array
    disturbance_schedule: DisturbanceSchedule


@dataclass(frozen=True)
class ChlorineBenchmarkConfig:
    target_residual: float = 1.5
    dt: float = 0.25
    reward_profile: str = "tracking"
    quality_floor: float = 1.0
    dose_cost_weight: float = 0.0
    dose_movement_weight: float = 0.0

    dosing: Drive | None = None

    basin_volume: float = 400.0
    basin_segments: int = 10
    basin_tau: float = 1.0

    pump_max_dose: float = 8.0
    pump_min_dose: float = 0.0
    pump_max_ramp_rate: float = 10.0  # symmetric (chemical dosing pump)

    pi_kp: float = 0.1
    pi_ki: float = 0.1
    pi_kd: float = 0.0
    pi_ff: float = 3.0

    flow_noise_std: float = 0.5
    flow_bias: float = 0.0
    flow_dropout_probability: float = 0.0

    residual_noise_std: float = 0.02
    residual_t90: float = 0.4781223223482996  # old a=0.3 every 0.25 h: T90 = -ln10*0.25h/ln(0.3)
    residual_drift_std_per_sqrt_h: float = 0.002  # old sigma=0.001/step at dt=0.25 h: sigma/sqrt(dt)

    mean_flow: float = 75.0
    diurnal_amplitude: float = 20.0
    min_flow: float = 50.0
    max_flow: float = 100.0
    demand_offset: float = 0.0
    flow_demand_coefficient: float = 0.005
    demand_noise_std: float = 0.01
    drift_scale: float = 0.2
    steps_per_day: int = 96

    max_disturbance_events: int = 16
    # (start_step, end_step, magnitude, type_id); windows are half-open and
    # magnitudes use the native units of the selected disturbance type.
    disturbance_events: tuple[DisturbanceEvent, ...] = ()

    def __post_init__(self) -> None:
        if self.dosing is None:
            object.__setattr__(self, "dosing", Open("dose", self.pump_min_dose, self.pump_max_dose))


def direct_dosing(config: ChlorineBenchmarkConfig) -> Open:
    """Build an open dose source using the configured pump limits."""
    return Open("dose", config.pump_min_dose, config.pump_max_dose)


def supervisory_dosing(config: ChlorineBenchmarkConfig, setpoint: Open) -> Loop:
    """Build a supervisory dose loop whose setpoint is an open source."""
    return Loop(_dosing_controller(config), "residual", setpoint, LoopModeCodes(remote=1, local=0))


def feedforward_dosing(config: ChlorineBenchmarkConfig, residual: Open) -> Loop:
    """Build a fixed-setpoint dose loop with an open output residual."""
    return Loop(
        _dosing_controller(config),
        "residual",
        Fixed(config.target_residual),
        LoopModeCodes(remote=1, local=0),
        residual,
    )


def _dosing_controller(config: ChlorineBenchmarkConfig) -> PIControllerAdapter | PIDControllerAdapter:
    pi_params = PIControllerParams(
        kp=config.pi_kp,
        ki=config.pi_ki,
        ff=config.pi_ff,
        output_min=config.pump_min_dose,
        output_max=config.pump_max_dose,
    )
    if config.pi_kd == 0.0:
        return PIControllerAdapter(pi_params)
    return PIDControllerAdapter(
        PIDControllerParams(
            kp=config.pi_kp,
            ki=config.pi_ki,
            kd=config.pi_kd,
            ff=config.pi_ff,
            output_min=config.pump_min_dose,
            output_max=config.pump_max_dose,
            max_integral=integral_limit(pi_params),
        )
    )


def make_chlorine_benchmark(
    config: ChlorineBenchmarkConfig,
) -> tuple[
    Callable[[jax.Array], tuple[PlantState, jax.Array]],
    Callable[[PlantState, jax.Array, jax.Array], tuple[PlantState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]],
]:
    max_disturbance_events = validate_disturbance_events(
        config.max_disturbance_events,
        config.disturbance_events,
    )
    if config.reward_profile not in {"tracking", "supervisory-floor"}:
        raise ValueError("reward_profile must be tracking or supervisory-floor")
    if config.quality_floor < 0.0:
        raise ValueError("quality_floor must be non-negative")
    if config.dose_cost_weight < 0.0:
        raise ValueError("dose_cost_weight must be non-negative")
    if config.dose_movement_weight < 0.0:
        raise ValueError("dose_movement_weight must be non-negative")
    dose_range = config.pump_max_dose - config.pump_min_dose
    if dose_range <= 0.0:
        raise ValueError("pump_max_dose must exceed pump_min_dose")

    basin_params = ContactBasinParams(
        total_volume=config.basin_volume,
        n_segments=config.basin_segments,
        tau=config.basin_tau,
    )
    flow_sensor_params = FlowSensorParams(
        noise_std=config.flow_noise_std,
        bias=config.flow_bias,
        dropout_probability=config.flow_dropout_probability,
    )
    source_params = DiurnalSourceParams(
        mean_flow=config.mean_flow,
        diurnal_amplitude=config.diurnal_amplitude,
        min_flow=config.min_flow,
        max_flow=config.max_flow,
        demand_offset=config.demand_offset,
        flow_demand_coefficient=config.flow_demand_coefficient,
        demand_noise_std=config.demand_noise_std,
        drift_scale=config.drift_scale,
        steps_per_day=config.steps_per_day,
    )

    dosing_params = DosingSystemParams(
        base_setpoint=config.target_residual,
        sensor_noise_std=config.residual_noise_std,
        sensor_t90=config.residual_t90,
        sensor_drift_std_per_sqrt_h=config.residual_drift_std_per_sqrt_h,
        kp=config.pi_kp,
        ki=config.pi_ki,
        kd=config.pi_kd,
        ff=config.pi_ff,
        output_min=config.pump_min_dose,
        output_max=config.pump_max_dose,
        max_ramp_up=config.pump_max_ramp_rate,
        max_ramp_down=config.pump_max_ramp_rate,
    )

    pi_params = PIControllerParams(
        kp=config.pi_kp,
        ki=config.pi_ki,
        ff=config.pi_ff,
        output_min=config.pump_min_dose,
        output_max=config.pump_max_dose,
    )
    drive = config.dosing
    if drive is None:
        raise ValueError("chlorine dosing drive must be configured")
    drives = {"dose": drive}
    action_space = ActionSpace.collect(tuple(drives.values()), default_period=1)
    if len(action_space.names) != 1:
        raise ValueError("chlorine dosing must declare exactly one open action")
    handle_bounds = {"dose": (config.pump_min_dose, config.pump_max_dose)}

    dt = jnp.array(config.dt)
    target_residual = jnp.array(config.target_residual)

    def _build_observation(
        signal_bus: SignalBus,
        last_dose: jax.Array,
        target_residual: jax.Array,
    ) -> jax.Array:
        return jnp.array([last_dose, signal_bus.outlet_residual, target_residual, signal_bus.flow])

    def reset(rng_key: jax.Array) -> tuple[PlantState, jax.Array]:
        k1, k2, k3, k4 = jax.random.split(rng_key, 4)

        src_state = source_reset(k1)
        bas_state = basin_reset(basin_params, k2)
        fs_state = flow_sensor_reset(k3)
        ds_state = dosing_reset(0.0, config.pi_ff, k4)
        controls = initial_state(drives, action_space, k4)
        if isinstance(drive, Loop):
            loop_state = controls.loop_states["dose"]
            if isinstance(loop_state, PIControllerState):
                loop_state = PIControllerState(integral=ds_state.pi_integral)
            elif isinstance(loop_state, PIDControllerState):
                loop_state = PIDControllerState(
                    pi=PIControllerState(integral=ds_state.pi_integral),
                    derivative=DerivativeState(ds_state.pi_previous_measurement, ds_state.pi_initialized),
                )
            controls = controls._replace(loop_states={"dose": loop_state})
        last_dose = jnp.array(0.0)

        disturbance_schedule = create_empty(max_disturbance_events)
        for start_step, end_step, magnitude, type_id in config.disturbance_events:
            disturbance_schedule = add_event(
                disturbance_schedule,
                start_step=start_step,
                end_step=end_step,
                magnitude=magnitude,
                type_id=type_id,
            )

        plant_state = PlantState(
            step_count=jnp.array(0, dtype=jnp.int32),
            source_state=src_state,
            basin_state=bas_state,
            flow_sensor_state=fs_state,
            dosing_loop=ds_state,
            controls=controls,
            last_dose=last_dose,
            disturbance_schedule=disturbance_schedule,
        )

        signal_bus = SignalBus(flow=jnp.array(0.0), outlet_residual=jnp.array(0.0))
        obs = _build_observation(signal_bus, last_dose, target_residual)
        return plant_state, obs

    def step(state: PlantState, action: jax.Array, rng_key: jax.Array) -> tuple[PlantState, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        k1, k2, k3, k4, k5 = jax.random.split(rng_key, 5)

        # 1. Source generates flow + demand
        new_source_state, transport, flow, demand = source_step(
            state.source_state,
            state.step_count,
            source_params,
            k1,
        )

        # 1.5 Apply active disturbances at the influent boundary. All
        # downstream units and measured influent signals must use this result.
        transport = apply_active(state.disturbance_schedule, transport, state.step_count)
        flow = transport.hydraulics.flow
        demand = transport.composition.demand

        # 2. Dosing loop: reads previous outlet residual from sensor state,
        #    computes dose based on control mode
        current_residual = state.basin_state.segments[-1, 0]
        new_sensor, sensed_residual = dosing_sense(state.dosing_loop, current_residual, dosing_params, dt)
        open_actions = {action_space.names[0]: action}
        controls = latch_open_actions(action_space, state.controls, open_actions)
        control_output = step_controls(
            drives,
            (),
            handle_bounds,
            controls,
            state.step_count * dt,
            None,
            {"residual": sensed_residual},
            dt,
        )
        realized_dose = control_output.commands["dose"]
        if isinstance(drive, Open):
            if config.pi_kd == 0.0:
                diagnostic_state, pi_result = pi_step(
                    PIControllerState(integral=state.dosing_loop.pi_integral),
                    sensed_residual,
                    jnp.asarray(config.target_residual),
                    pi_params,
                    dt,
                )
                new_dosing = replace(state.dosing_loop, sensor=new_sensor, pi_integral=diagnostic_state.integral)
            else:
                diagnostic_state, pi_result = pid_step(
                    PIDControllerState(
                        pi=PIControllerState(integral=state.dosing_loop.pi_integral),
                        derivative=DerivativeState(state.dosing_loop.pi_previous_measurement, state.dosing_loop.pi_initialized),
                    ),
                    sensed_residual,
                    jnp.asarray(config.target_residual),
                    PIDControllerParams(
                        kp=config.pi_kp,
                        ki=config.pi_ki,
                        kd=config.pi_kd,
                        ff=config.pi_ff,
                        output_min=config.pump_min_dose,
                        output_max=config.pump_max_dose,
                        max_integral=integral_limit(pi_params),
                    ),
                    dt,
                )
                new_dosing = replace(
                    state.dosing_loop,
                    sensor=new_sensor,
                    pi_integral=diagnostic_state.pi.integral,
                    pi_previous_measurement=sensed_residual,
                    pi_initialized=jnp.array(True),
                )
            pi_dose = pi_result.saturated
        else:
            loop_state = control_output.state.loop_states["dose"]
            pi_dose = control_output.loops["dose"].raw_output
            if isinstance(loop_state, PIControllerState):
                new_dosing = replace(state.dosing_loop, sensor=new_sensor, pi_integral=loop_state.integral)
            elif isinstance(loop_state, PIDControllerState):
                new_dosing = replace(
                    state.dosing_loop,
                    sensor=new_sensor,
                    pi_integral=loop_state.pi.integral,
                    pi_previous_measurement=loop_state.derivative.previous_measurement,
                    pi_initialized=loop_state.derivative.initialized,
                )
            else:
                raise TypeError("chlorine dose loop state must be PIControllerState or PIDControllerState")
        new_dosing, realized_dose = dosing_actuate(new_dosing, realized_dose, dosing_params, dt)

        # 3. Dose injector adds chlorine to the transport composition
        _, mixed_transport = doser_step(ChlorineDoserState(), transport, realized_dose, dt, k3)

        # 4. Contact basin advances
        new_basin_state, outlet_residual = basin_step(
            state.basin_state,
            mixed_transport,
            basin_params,
            dt,
            k4,
        )

        # 5. Flow sensor
        new_flow_state, sensed_flow = flow_sensor_step(
            state.flow_sensor_state,
            flow,
            flow_sensor_params,
            k5,
        )

        # 6. Build observation
        signal_bus = SignalBus(flow=sensed_flow, outlet_residual=sensed_residual)
        obs = _build_observation(signal_bus, realized_dose, target_residual)

        # 7. Reward (from sensor reading — matches what an online agent would see)
        tracking_error_cost = (sensed_residual - target_residual) ** 2
        quality_cost = jnp.maximum(
            jnp.array(config.quality_floor) - sensed_residual,
            0.0,
        ) ** 2
        normalized_dose = (
            realized_dose - config.pump_min_dose
        ) / dose_range
        dose_cost = config.dose_cost_weight * normalized_dose**2
        normalized_dose_delta = (realized_dose - state.last_dose) / dose_range
        dose_movement_cost = (
            config.dose_movement_weight * normalized_dose_delta**2
        )
        if config.reward_profile == "tracking":
            reward = -tracking_error_cost
        else:
            reward = -(quality_cost + dose_cost + dose_movement_cost)

        new_state = PlantState(
            step_count=state.step_count + 1,
            source_state=new_source_state,
            basin_state=new_basin_state,
            flow_sensor_state=new_flow_state,
            dosing_loop=new_dosing,
            controls=control_output.state,
            last_dose=realized_dose,
            disturbance_schedule=state.disturbance_schedule,
        )

        info: dict[str, jax.Array] = {
            "pi_dose": pi_dose,
            "sensed_residual": sensed_residual,
            "outlet_residual": outlet_residual,
            "flow": flow,
            "demand": demand,
            "realized_dose": realized_dose,
            "tracking_error_cost": tracking_error_cost,
            "quality_cost": quality_cost,
            "dose_cost": dose_cost,
            "dose_movement_cost": dose_movement_cost,
        }

        done = jnp.array(False)
        return new_state, obs, reward, done, info

    return reset, step
