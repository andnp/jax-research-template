import jax
import jax.numpy as jnp

from process_control.actuators.ramp_limited import RampLimitedActuatorState
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerState
from process_control.instrumentation import (
    LevelSensor,
    LevelSensorParams,
    PILevelLoop,
    PILevelLoopParams,
    RampLimitedPump,
    RampPumpParams,
)


def test_level_sensor_applies_lag_and_declared_range():
    """The equalization level instrument returns a finite ranged reading after sampling the plant."""
    adapter = LevelSensor()
    params = LevelSensorParams(jnp.array(0.25), jnp.array(0.0), jnp.array(5.0), jnp.array(0.0), jnp.array(1.0))
    state = adapter.reset(jnp.array(1.0), jax.random.key(1), params)

    next_state, reading = adapter.sample(state, jnp.array(9.0), params, jnp.array(0.25))

    assert jnp.isfinite(reading)
    assert reading <= params.high
    assert adapter.reading(next_state) == reading


def test_ramp_pump_limits_manipulated_flow():
    """The equalization outlet pump applies its configured rate limit to a direct command."""
    adapter = RampLimitedPump()
    params = RampPumpParams(jnp.array(0.0), jnp.array(100.0), jnp.array(10.0))
    state = adapter.reset(jnp.array(0.0), params)

    next_state, realized = adapter.apply(state, jnp.array(50.0), params, jnp.array(1.0))

    assert realized == 10.0
    assert next_state.current_output == realized


def test_pi_level_loop_uses_traced_mode_and_holds_manual_integral():
    """A local loop mode selects its local setpoint rather than the action setpoint."""
    adapter = PILevelLoop(LoopModeCodes(remote=1, local=0, manual=(2,)))
    params = PILevelLoopParams(
        jnp.array(1.0), jnp.array(1.0), jnp.array(0.0), jnp.array(0.0), jnp.array(10.0),
        jnp.array(0), jnp.array(2.0),
    )
    state = PIControllerState(integral=jnp.array(3.0))

    _, command = adapter.update(state, jnp.array(0.0), jnp.array(8.0), params, jnp.array(1.0))

    assert command == 7.0
    assert _.integral != state.integral

    manual_params = PILevelLoopParams(
        params.kp, params.ki, params.ff, params.low, params.high, jnp.array(2), params.local_setpoint
    )
    held_state, _ = adapter.update(state, jnp.array(0.0), jnp.array(8.0), manual_params, jnp.array(1.0))
    assert held_state.integral == state.integral

    remote_params = PILevelLoopParams(
        params.kp, jnp.array(0.0), params.ff, params.low, jnp.array(100.0), jnp.array(1), params.local_setpoint
    )
    _, remote_command = jax.jit(adapter.update)(state, jnp.array(0.0), jnp.array(8.0), remote_params, jnp.array(1.0))
    assert remote_command == 8.0
