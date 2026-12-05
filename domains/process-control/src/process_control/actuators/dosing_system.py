"""Chemical dosing subsystem: sensor + PI controller + ramp-limited pump.

Models a complete dosing loop as found on real plants.  Supports three
RL integration modes via ``control_mode``:

  DIRECT (0)       – RL action IS the actuator command (bypass PI).
  SUPERVISORY (1)  – RL action IS the setpoint; the inner PI drives the pump.
  FEEDFORWARD (2)  – PI runs at a fixed base setpoint; RL action is a
                     delta added to the PI output.

In all modes, the sensor and PI controller always run — the sensor provides
the observation, and the PI provides a baseline for comparison or feedforward.

Configurable PID tuning lets the benchmark reproduce real-world behavior
like integrator windup, slow response, and overshoot from poorly-tuned
plant controllers.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.ramp_limited import RampLimitedActuatorParams, RampLimitedActuatorState
from process_control.actuators.ramp_limited import step as ramp_limited_step
from process_control.controllers.derivative import DerivativeState
from process_control.controllers.pi_controller import (
    PIControllerParams,
    PIControllerState,
    integral_limit,
    track_output,
)
from process_control.controllers.pi_controller import (
    step_with_diagnostics as pi_step,
)
from process_control.controllers.pid_controller import (
    PIDControllerParams,
    PIDControllerState,
)
from process_control.controllers.pid_controller import (
    step_with_diagnostics as pid_step_with_diagnostics,
)
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step

# ── Control integration modes ────────────────────────────────────────
DIRECT: int = 0
SUPERVISORY: int = 1
FEEDFORWARD: int = 2


@jax_dataclass
class DosingSystemParams:
    # ── Control mode ──────────────────────────────────────────────
    control_mode: int = 1  # DIRECT=0, SUPERVISORY=1, FEEDFORWARD=2
    base_setpoint: float | jax.Array = 0.0  # fixed setpoint used in FEEDFORWARD mode

    # ── Sensor (continuous probe: noise + lag + drift) ────────────
    sensor_noise_std: float | jax.Array = 0.05
    sensor_t90: float | jax.Array = 1.0
    sensor_drift_std_per_sqrt_h: float | jax.Array = 0.0

    # ── PI controller ─────────────────────────────────────────────
    kp: float | jax.Array = 2.0
    ki: float | jax.Array = 0.5
    kd: float | jax.Array = 0.0
    ff: float | jax.Array = 50.0  # feed-forward bias (resting actuator output)
    output_min: float | jax.Array = 0.0  # min pump command (% or dose units)
    output_max: float | jax.Array = 125.0  # max pump command
    max_integral: float | jax.Array | None = None  # anti-windup clamp; None sizes it to the PI output range
    setpoint_weight: float | jax.Array = 1.0  # proportional action on setpoint_weight · SP − PV

    # ── Pump actuator ─────────────────────────────────────────────
    max_ramp_up: float | jax.Array = 50.0  # max output increase per hour
    max_ramp_down: float | jax.Array = 50.0  # max output decrease per hour (coast-down)
    startup_delay: float | jax.Array = 0.0  # hours of VFD init when going from off to on


@jax_dataclass
class DosingSystemState:
    sensor: SensorState
    pi_integral: jax.Array
    pi_previous_measurement: jax.Array
    pi_initialized: jax.Array
    actuator_output: jax.Array
    startup_remaining: jax.Array

    @staticmethod
    def create(
        sensor_key: jax.Array,
        initial_pv: float | jax.Array = 0.0,
        initial_output: float | jax.Array = 50.0,
    ) -> "DosingSystemState":
        placeholder = SensorParams(SensorClass(t90=1.0, order=1), low=-jnp.inf, high=jnp.inf, noise_std=0.0)
        return DosingSystemState(
            sensor=sensor_reset(jnp.asarray(initial_pv), placeholder, sensor_key),
            pi_integral=jnp.array(0.0),
            pi_previous_measurement=jnp.array(0.0),
            pi_initialized=jnp.array(False),
            actuator_output=jnp.array(initial_output),
            startup_remaining=jnp.array(0.0),
        )


def _pi_params(params: DosingSystemParams):
    return PIControllerParams(
        kp=params.kp,
        ki=params.ki,
        ff=params.ff,
        output_min=params.output_min,
        output_max=params.output_max,
        max_integral=params.max_integral,
        setpoint_weight=params.setpoint_weight,
    )


def reset(
    initial_pv: float | jax.Array, initial_output: float | jax.Array, rng_key: jax.Array, params: DosingSystemParams | None = None
) -> DosingSystemState:
    """A loop whose integral holds the resting output `ff` at the base setpoint, whatever the setpoint weight; without
    `params` the integral starts at zero."""
    state = DosingSystemState.create(rng_key, initial_pv, initial_output)
    if params is None:
        return state
    base = jnp.asarray(params.base_setpoint)
    integral = track_output(PIControllerState.create(), base, base, jnp.asarray(params.ff), _pi_params(params)).integral
    return replace(state, pi_integral=integral)


def sense(
    state: DosingSystemState,
    true_pv: jax.Array,
    params: DosingSystemParams,
    dt: jax.Array,
    measured_pv: jax.Array | None = None,
) -> tuple[SensorState, jax.Array]:
    """Advance the dosing sensor, or accept a measurement supplied by the flowsheet."""
    if measured_pv is not None:
        return replace(state.sensor, reading=measured_pv, pending=measured_pv), measured_pv
    sensor_params = SensorParams(
        SensorClass(t90=params.sensor_t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=params.sensor_noise_std,
        drift_std_per_sqrt_h=params.sensor_drift_std_per_sqrt_h,
    )
    return sensor_step(state.sensor, true_pv, sensor_params, dt)


def actuate(
    state: DosingSystemState,
    command: jax.Array,
    params: DosingSystemParams,
    dt: jax.Array,
) -> tuple[DosingSystemState, jax.Array]:
    """Apply startup delay and ramp limits to an already selected pump command."""
    command = jnp.clip(command, params.output_min, params.output_max)
    was_off = state.actuator_output <= params.output_min
    wants_on = command > params.output_min
    timer_expired = state.startup_remaining <= 0.0
    new_startup = jnp.where(
        was_off & wants_on & timer_expired,
        jnp.array(params.startup_delay),
        jnp.maximum(state.startup_remaining - dt, 0.0),
    )
    effective_command = jnp.where(new_startup > 0.0, params.output_min, command)
    _, new_output = ramp_limited_step(
        RampLimitedActuatorState(current_output=state.actuator_output),
        effective_command,
        RampLimitedActuatorParams(
            max_output=params.output_max,
            min_output=params.output_min,
            max_ramp_up=params.max_ramp_up,
            max_ramp_down=params.max_ramp_down,
        ),
        dt,
    )
    return replace(state, actuator_output=new_output, startup_remaining=new_startup), new_output


def step(
    state: DosingSystemState,
    action: jax.Array,
    true_pv: jax.Array,
    params: DosingSystemParams,
    dt: jax.Array,
    rng_key: jax.Array,
    measured_pv: jax.Array | None = None,
    manual: ArrayLike = False,
    manual_output: ArrayLike = 0.0,
) -> tuple[DosingSystemState, jax.Array, jax.Array, jax.Array]:
    """Run one cycle of the dosing loop.

    The ``action`` parameter is interpreted based on ``params.control_mode``:
      - DIRECT (0):      action is the raw actuator command
      - SUPERVISORY (1): action is the setpoint for the PI controller
      - FEEDFORWARD (2): action is a delta added to the PI output

    Returns:
        (new_state, sensed_pv, actuator_output, pi_output)
        - sensed_pv:   what the sensor reports (noisy, lagged, drifted)
        - actuator_output: realized command after ramp limiting
        - pi_output:   raw PI controller output (before ramp limiting)

    ``measured_pv`` lets a composed sensor subsystem provide the controller input. While ``manual`` holds, the
    command is ``manual_output`` and the controller tracks it so the return to automatic is bumpless.
    """
    del rng_key
    # ── 1. Sensor: noise + response time + drift ────────────────
    sensor_state, sensed_pv = sense(state, true_pv, params, dt, measured_pv)

    # ── 2. PI controller (always runs) ────────────────────────────
    # In SUPERVISORY mode: action is the setpoint
    # In DIRECT/FEEDFORWARD mode: use fixed base_setpoint
    pi_setpoint = jnp.where(
        params.control_mode == SUPERVISORY,
        action,
        jnp.array(params.base_setpoint),
    )
    pi_params = _pi_params(params)
    if params.kd == 0.0:
        pi_state, pi_result = pi_step(
            PIControllerState(integral=state.pi_integral),
            sensed_pv,
            pi_setpoint,
            pi_params,
            dt,
        )
        new_integral = pi_state.integral
    else:
        pid_state, pi_result = pid_step_with_diagnostics(
            PIDControllerState(
                pi=PIControllerState(integral=state.pi_integral),
                derivative=DerivativeState(
                    previous_measurement=state.pi_previous_measurement,
                    initialized=state.pi_initialized,
                ),
            ),
            sensed_pv,
            pi_setpoint,
            PIDControllerParams(
                kp=params.kp,
                ki=params.ki,
                kd=params.kd,
                ff=params.ff,
                output_min=params.output_min,
                output_max=params.output_max,
                max_integral=integral_limit(pi_params),
            ),
            dt,
        )
        new_integral = pid_state.pi.integral
    pi_output = pi_result.saturated

    # ── 3. Mode-dependent pump command ────────────────────────────
    # DIRECT:      pump = action (raw command)
    # SUPERVISORY: pump = PI output
    # FEEDFORWARD: pump = PI output + action (delta)
    command = jnp.where(
        params.control_mode == DIRECT,
        action,
        jnp.where(
            params.control_mode == SUPERVISORY,
            pi_output,
            pi_output + action,  # FEEDFORWARD
        ),
    )
    command = jnp.clip(jnp.where(manual, manual_output, command), params.output_min, params.output_max)
    tracked = track_output(PIControllerState(integral=new_integral), sensed_pv, pi_setpoint, command, pi_params)
    new_integral = jnp.where(manual, tracked.integral, new_integral)

    # ── 4. Startup delay and asymmetric pump ramp ────────────────
    sensed_state = replace(state, sensor=sensor_state)
    actuated_state, new_output = actuate(sensed_state, command, params, dt)

    new_state = replace(
        actuated_state,
        pi_integral=new_integral,
        pi_previous_measurement=sensed_pv,
        pi_initialized=jnp.array(True),
    )
    return new_state, sensed_pv, new_output, pi_output
