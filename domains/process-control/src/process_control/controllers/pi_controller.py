from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass


@dataclass(frozen=True)
class PIControllerParams:
    kp: float | jax.Array
    ki: float | jax.Array
    ff: float | jax.Array
    output_min: float | jax.Array
    output_max: float | jax.Array
    max_integral: float | jax.Array | None = None
    tracking_time: float | jax.Array | None = None
    # Setpoint weight b: the proportional term acts on b·SP − PV, so b < 1 softens the kick from a setpoint move.
    setpoint_weight: float | jax.Array = 1.0


def proportional_error(measurement: jax.Array, setpoint: jax.Array, params: PIControllerParams):
    return params.setpoint_weight * setpoint - measurement


@jax_dataclass
class PIControllerState:
    integral: jax.Array

    @staticmethod
    def create() -> "PIControllerState":
        return PIControllerState(integral=jnp.array(0.0))


@jax_dataclass
class PIControllerOutput:
    """PI output before and after actuator saturation."""

    raw: jax.Array
    saturated: jax.Array
    is_saturated: jax.Array


def integral_limit(params: PIControllerParams):
    """Anti-windup clamp: explicit `max_integral`, else the smallest bound letting the integral term span the output range from `ff`.

    The guarantee covers the PI output itself; a delta added after saturation
    (FEEDFORWARD dosing) is outside it. Zero `ki` has no integral authority to
    size, so the integral is pinned at zero.
    """
    if params.max_integral is not None:
        return params.max_integral
    authority = jnp.maximum(params.output_max - params.ff, params.ff - params.output_min)
    has_integral_action = params.ki != 0.0
    return jnp.where(has_integral_action, authority / jnp.where(has_integral_action, jnp.abs(params.ki), 1.0), 0.0)


def reset(rng_key: jax.Array) -> PIControllerState:
    return PIControllerState.create()


def step(
    state: PIControllerState,
    measurement: jax.Array,
    setpoint: jax.Array,
    params: PIControllerParams,
    dt: jax.Array,
    hold: bool | jax.Array = False,
) -> tuple[PIControllerState, jax.Array]:
    """Advance the PI controller using conditional-integration anti-windup."""
    new_state, result = step_with_diagnostics(state, measurement, setpoint, params, dt, hold)
    return new_state, result.saturated


def step_with_diagnostics(
    state: PIControllerState,
    measurement: jax.Array,
    setpoint: jax.Array,
    params: PIControllerParams,
    dt: jax.Array,
    hold: bool | jax.Array = False,
) -> tuple[PIControllerState, PIControllerOutput]:
    """Advance the PI controller and report raw and saturated outputs.

    With a `tracking_time` Tt, back-calculation feeds the saturation excess (u_sat − u_raw) / Tt into
    the integral term instead of conditional integration. With the error held over dt the integral
    follows a piecewise-linear ODE, which is solved exactly, so it stays stable when dt exceeds Tt.
    """
    error = setpoint - measurement
    proportional = params.kp * proportional_error(measurement, setpoint, params) + params.ff
    if params.tracking_time is not None:
        new_state, result = _back_calculation_step(state, error, proportional, params, params.tracking_time, dt)
    else:
        max_integral = integral_limit(params)
        candidate_integral = jnp.clip(state.integral + error * dt, -max_integral, max_integral)
        candidate_output = proportional + params.ki * candidate_integral

        integral_output_change = params.ki * error * dt
        drives_further_high = (candidate_output > params.output_max) & (integral_output_change > 0.0)
        drives_further_low = (candidate_output < params.output_min) & (integral_output_change < 0.0)
        new_integral = jnp.where(
            drives_further_high | drives_further_low,
            state.integral,
            candidate_integral,
        )
        raw_output = proportional + params.ki * new_integral
        saturated_output = jnp.clip(raw_output, params.output_min, params.output_max)
        result = PIControllerOutput(
            raw=raw_output,
            saturated=saturated_output,
            is_saturated=raw_output != saturated_output,
        )
        new_state = PIControllerState(integral=new_integral)
    held_state = PIControllerState(integral=jnp.where(hold, state.integral, new_state.integral))
    return held_state, result


def _back_calculation_step(
    state: PIControllerState,
    error: jax.Array,
    proportional: jax.Array,
    params: PIControllerParams,
    tracking_time: float | jax.Array,
    dt: jax.Array,
) -> tuple[PIControllerState, PIControllerOutput]:
    has_integral_action = params.ki != 0.0
    current = proportional + params.ki * state.integral
    raw = _track(current, params.ki * error, params.output_min, params.output_max, tracking_time, dt)
    new_integral = jnp.where(has_integral_action, (raw - proportional) / jnp.where(has_integral_action, params.ki, 1.0), state.integral)

    raw_output = proportional + params.ki * new_integral
    saturated_output = jnp.clip(raw_output, params.output_min, params.output_max)
    result = PIControllerOutput(raw=raw_output, saturated=saturated_output, is_saturated=raw_output != saturated_output)
    return PIControllerState(integral=new_integral), result


def _track(
    raw: jax.Array,
    rate: jax.Array,
    low: float | jax.Array,
    high: float | jax.Array,
    tracking_time: float | jax.Array,
    dt: jax.Array,
) -> jax.Array:
    """Solve du/dt = rate + (clip(u) − u) / Tt exactly over dt.

    The raw output u moves at the integral rate inside the limits and relaxes toward limit + rate·Tt beyond
    them, so it crosses each limit at most once: from one saturated side through the range into the
    other takes three segments.
    """
    remaining = jnp.asarray(dt)
    for _ in range(3):
        above = (raw > high) | ((raw == high) & (rate > 0.0))
        below = (raw < low) | ((raw == low) & (rate < 0.0))
        saturated = above | below

        limit = jnp.where(above, high, low)
        target = limit + rate * tracking_time
        leaves = jnp.where(above, target < high, target > low)
        ratio = jnp.where(leaves, (raw - target) / jnp.where(leaves, limit - target, 1.0), 1.0)
        boundary = jnp.where(rate > 0.0, high, low)
        moving = rate != 0.0
        exit_time = jnp.where(
            saturated,
            jnp.where(leaves, tracking_time * jnp.log(jnp.maximum(ratio, 1.0)), jnp.inf),
            jnp.where(moving, (boundary - raw) / jnp.where(moving, rate, 1.0), jnp.inf),
        )

        elapsed = jnp.minimum(remaining, exit_time)
        flowed = jnp.where(saturated, target + (raw - target) * jnp.exp(-elapsed / tracking_time), raw + rate * elapsed)
        raw = jnp.where(exit_time <= remaining, jnp.where(saturated, limit, boundary), flowed)
        remaining = remaining - elapsed
    return raw


def track_output(
    state: PIControllerState,
    measurement: jax.Array,
    setpoint: jax.Array,
    output: jax.Array,
    params: PIControllerParams,
) -> PIControllerState:
    """Track a manual output so a later automatic transfer is bumpless."""
    has_integral_action = params.ki != 0.0
    safe_ki = jnp.where(has_integral_action, params.ki, 1.0)
    proportional = params.kp * proportional_error(measurement, setpoint, params)
    tracked_integral = jnp.where(
        has_integral_action,
        (jnp.clip(output, params.output_min, params.output_max) - params.ff - proportional) / safe_ki,
        state.integral,
    )
    max_integral = integral_limit(params)
    return PIControllerState(integral=jnp.clip(tracked_integral, -max_integral, max_integral))


def standard_form(
    gain: float, integral_time: float, offset: float, output_min: float, output_max: float, tracking_time: float | None = None
) -> PIControllerParams:
    """PI parameters for u = offset + K (e + (1/Ti) ∫e), the form BSM1 states its controllers in."""
    return PIControllerParams(
        kp=gain, ki=gain / integral_time, ff=offset, output_min=output_min, output_max=output_max, tracking_time=tracking_time
    )


def simc_pi(
    process_gain: float,
    time_constant: float,
    dead_time: float,
    closed_loop_time: float,
    offset: float,
    output_min: float,
    output_max: float,
    tracking_time: float | None = None,
) -> PIControllerParams:
    """Skogestad's SIMC PI tuning of a first-order-plus-dead-time process (https://doi.org/10.1016/S0959-1524(02)00062-8).

    The integral time is capped at 4 (closed-loop time + dead time) so a lag-dominant process still rejects load
    disturbances in about the closed-loop time. Choosing the closed-loop time equal to the dead time is the SIMC
    rule for tight control with good robustness.
    """
    gain = time_constant / (process_gain * (closed_loop_time + dead_time))
    integral_time = min(time_constant, 4.0 * (closed_loop_time + dead_time))
    return standard_form(gain, integral_time, offset, output_min, output_max, tracking_time)


# BSM1 default closed-loop controllers, converted from days to hours: kLa in reactor 5 on its DO
# (h⁻¹ per g/m³) and the internal recycle Qa on reactor 2 nitrate (m³/h per g N/m³). K, Ti and Tt are
# from Alex et al. (2008), Appendix 3; the offsets are those of the reference BSM1 implementation.
BSM1_OXYGEN_CONTROLLER = standard_form(
    gain=25.0 / 24.0, integral_time=0.002 * 24.0, tracking_time=0.001 * 24.0, offset=144.0 / 24.0, output_min=0.0, output_max=360.0 / 24.0
)
BSM1_NITRATE_CONTROLLER = standard_form(
    gain=10000.0 / 24.0, integral_time=0.025 * 24.0, tracking_time=0.015 * 24.0, offset=18500.0 / 24.0, output_min=0.0, output_max=92230.0 / 24.0
)
