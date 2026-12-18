import jax
import jax.numpy as jnp
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, track_output
from process_control.controllers.pi_controller import step as pi_step
from process_control.instrumentation import (
    LevelSensor,
    LevelSensorParams,
    PassthroughActuator,
    PILevelLoop,
    PILevelLoopParams,
    RampLimitedPump,
    RampPumpParams,
)


def test_level_sensor_applies_lag_and_declared_range():
    """The equalization level instrument returns a finite ranged reading after sampling the plant."""
    adapter = LevelSensor()
    params = LevelSensorParams(jnp.array(0.25), jnp.array(0.0), jnp.array(5.0), jnp.array(0.0))
    state = adapter.reset(jnp.array(1.0), jax.random.key(1), params)

    next_state, reading = adapter.sample(state, jnp.array(9.0), params, 0.25, jax.random.key(2))

    assert jnp.isfinite(reading)
    assert reading <= params.high
    assert adapter.reading(next_state) == reading


def test_ramp_pump_limits_manipulated_flow():
    """The equalization outlet pump applies its configured rate limit to a direct command."""
    adapter = RampLimitedPump()
    params = RampPumpParams(jnp.array(0.0), jnp.array(100.0), jnp.array(10.0))
    state = adapter.reset(params)

    next_state, realized = adapter.apply(state, jnp.array(50.0), params, jnp.array(1.0))

    assert realized == 10.0
    assert next_state.current_output == realized


def test_passthrough_actuator_applies_discrete_command_at_the_boundary():
    """A discrete command has no ramp dynamics and is carried as the next output."""
    adapter = PassthroughActuator()
    initial = jnp.asarray(0.0)
    command = jnp.asarray(1.0)
    state = adapter.reset(initial)

    next_state, realized = jax.jit(adapter.apply)(state, command, initial, jnp.asarray(0.01))
    committed = adapter.commit(next_state, realized, initial)

    assert state == initial
    assert realized == command
    assert adapter.output(committed) == command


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


def test_pi_level_loop_tracks_manual_output_for_bumpless_transfer():
    """Manual output tracking matches the legacy PI state before returning to remote control."""
    modes = LoopModeCodes(remote=1, local=2, manual=(3,))
    adapter = PILevelLoop(modes)
    params = PILevelLoopParams(
        jnp.asarray(2.0), jnp.asarray(0.5), jnp.asarray(4.0), jnp.asarray(0.0), jnp.asarray(20.0),
        jnp.asarray(3), jnp.asarray(6.0), jnp.asarray(9.0),
    )
    state = PIControllerState(integral=jnp.asarray(1.5))
    controller_params = PIControllerParams(2.0, 0.5, 4.0, 0.0, 20.0)
    expected_tracked = track_output(state, jnp.asarray(3.0), jnp.asarray(6.0), jnp.asarray(9.0), controller_params)

    manual_state, manual_command = adapter.update(state, jnp.asarray(3.0), jnp.asarray(12.0), params, jnp.asarray(0.25))

    assert manual_command == 9.0
    assert manual_state.integral == expected_tracked.integral
    remote_params = PILevelLoopParams(
        params.kp, params.ki, params.ff, params.low, params.high, jnp.asarray(1), params.local_setpoint,
    )
    next_state, remote_command = adapter.update(
        manual_state, jnp.asarray(3.0), jnp.asarray(7.0), remote_params, jnp.asarray(0.25)
    )
    expected_state, expected_command = pi_step(
        manual_state, jnp.asarray(3.0), jnp.asarray(7.0), controller_params, jnp.asarray(0.25)
    )
    assert remote_command == expected_command
    assert next_state.integral == expected_state.integral
