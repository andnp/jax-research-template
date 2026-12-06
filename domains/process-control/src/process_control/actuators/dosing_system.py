"""Chemical dosing sensor and ramp-limited pump dynamics."""

from dataclasses import replace

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.actuators.ramp_limited import RampLimitedActuatorParams, RampLimitedActuatorState
from process_control.actuators.ramp_limited import step as ramp_limited_step
from process_control.sensors.response_time import SensorClass, SensorParams, SensorState
from process_control.sensors.response_time import reset as sensor_reset
from process_control.sensors.response_time import step as sensor_step


@jax_dataclass
class DosingSystemParams:
    # ── Sensor (continuous probe: noise + lag + drift) ────────────
    sensor_noise_std: float | jax.Array = 0.05
    sensor_t90: float | jax.Array = 1.0
    sensor_drift_std_per_sqrt_h: float | jax.Array = 0.0

    # ── Pump actuator ─────────────────────────────────────────────
    output_min: float | jax.Array = 0.0
    output_max: float | jax.Array = 125.0
    max_ramp_up: float | jax.Array = 50.0  # max output increase per hour
    max_ramp_down: float | jax.Array = 50.0  # max output decrease per hour (coast-down)
    startup_delay: float | jax.Array = 0.0  # hours of VFD init when going from off to on


@jax_dataclass
class DosingSystemState:
    sensor: SensorState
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
            actuator_output=jnp.array(initial_output),
            startup_remaining=jnp.array(0.0),
        )


def reset(
    initial_pv: float | jax.Array,
    initial_output: float | jax.Array,
    rng_key: jax.Array,
) -> DosingSystemState:
    """Reset the sensor and pump state."""
    return DosingSystemState.create(rng_key, initial_pv, initial_output)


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
