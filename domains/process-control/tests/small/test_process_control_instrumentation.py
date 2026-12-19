from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.controllers.derivative import DerivativeState
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.controllers.pi_controller import PIControllerState
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams, PIDLoopState
from process_control.instrumentation import LevelSensor, LevelSensorParams, PassthroughActuator


def test_level_sensor_applies_lag_and_declared_range():
    """The equalization level instrument returns a finite ranged reading after sampling the plant."""
    adapter = LevelSensor()
    params = LevelSensorParams(jnp.array(0.25), jnp.array(0.0), jnp.array(5.0), jnp.array(0.0))
    state = adapter.reset(jnp.array(1.0), jax.random.key(1), params)

    next_state, reading = adapter.sample(state, jnp.array(9.0), params, 0.25, jax.random.key(2))

    assert jnp.isfinite(reading)
    assert reading <= params.high
    assert adapter.reading(next_state) == reading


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


def _pid(mode: int, *, ki: float = 1.0, ff: float = 0.0, high: float = 10.0, manual_output: float | None = None) -> PIDLoopParams:
    return PIDLoopParams(
        kp=jnp.asarray(1.0), ki=jnp.asarray(ki), kd=jnp.asarray(0.0), feedforward=jnp.asarray(ff),
        output_low=jnp.asarray(0.0), output_high=jnp.asarray(high), mode=jnp.asarray(mode), local_setpoint=jnp.asarray(2.0),
        manual_output=None if manual_output is None else jnp.asarray(manual_output),
    )


def _with_integral(integral: float) -> PIDLoopState:
    return PIDLoopState(PIControllerState(jnp.asarray(integral)), DerivativeState(jnp.asarray(0.0), jnp.asarray(False)), jnp.asarray(0.0))


def test_pid_loop_mode_selects_the_local_or_remote_setpoint():
    """In local mode the loop follows its 2.0 local setpoint; in remote mode it follows the 8.0 action setpoint."""
    loop = PIDLoopInstrument(LoopModeCodes(remote=1, local=0, manual=(2,)))
    state = _with_integral(3.0)

    _, local = loop.update(state, jnp.asarray(0.0), jnp.asarray(8.0), _pid(0), jnp.asarray(1.0))
    _, remote = jax.jit(loop.update)(state, jnp.asarray(0.0), jnp.asarray(8.0), _pid(1, ki=0.0, high=100.0), jnp.asarray(1.0))

    assert local == 7.0
    assert remote == 8.0


def test_pid_loop_in_manual_holds_its_integral_without_a_manual_output():
    loop = PIDLoopInstrument(LoopModeCodes(remote=1, local=0, manual=(2,)))
    state = _with_integral(3.0)

    held, _ = loop.update(state, jnp.asarray(0.0), jnp.asarray(8.0), _pid(2), jnp.asarray(1.0))

    assert held.pi.integral == state.pi.integral


def test_pid_loop_tracks_a_manual_output_for_bumpless_transfer():
    """In manual the loop drives its manual output and tracks the integral so a return to remote starts from it."""
    loop = PIDLoopInstrument(LoopModeCodes(remote=1, local=2, manual=(3,)))
    manual = replace(_pid(3, ki=0.5, ff=4.0, high=20.0, manual_output=9.0), kp=jnp.asarray(2.0), local_setpoint=jnp.asarray(6.0))
    state = _with_integral(1.5)

    manual_state, manual_command = loop.update(state, jnp.asarray(3.0), jnp.asarray(12.0), manual, jnp.asarray(0.25))
    _, remote_command = loop.update(manual_state, jnp.asarray(3.0), jnp.asarray(6.0), replace(manual, mode=jnp.asarray(1)), jnp.asarray(0.25))

    assert manual_command == 9.0
    assert remote_command == pytest.approx(9.0 + 0.5 * 3.0 * 0.25)


def test_pid_loop_weights_the_setpoint_in_its_proportional_term():
    """With setpoint weight 0.5 a 4.0 setpoint over a 1.0 measurement gives a proportional error of 1.0."""
    loop = PIDLoopInstrument(LoopModeCodes(remote=1, local=0))
    params = replace(_pid(1, ki=0.0, high=100.0), setpoint_weight=jnp.asarray(0.5))

    _, command = loop.update(_with_integral(0.0), jnp.asarray(1.0), jnp.asarray(4.0), params, jnp.asarray(1.0))

    assert command == 1.0
