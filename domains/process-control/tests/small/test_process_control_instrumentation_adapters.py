import jax
import jax.numpy as jnp
from process_control.controllers.pid_instrument import PIDLoopInstrument, PIDLoopParams
from process_control.instrumentation import (
    FlowMeterInstrument,
    FlowMeterParams,
    RampLimitedPump,
    RampPumpParams,
    ResponseAnalyzerInstrument,
    ResponseAnalyzerParams,
)


def test_chlorine_residual_sensor_is_repeatable_for_a_fixed_key() -> None:
    """
    Apply the configured response, noise, range, and drift through the SDK sensor model.
    A fixed instrument key must reproduce the same measurement.
    """
    instrument = ResponseAnalyzerInstrument()
    params = ResponseAnalyzerParams(jnp.asarray(0.25), jnp.asarray(0.0), jnp.asarray(10.0), jnp.asarray(0.2), jnp.asarray(0.0))
    key = jax.random.PRNGKey(5)
    state = instrument.reset(jnp.asarray(1.0), key, params)

    next_a, value_a = instrument.sample(state, jnp.asarray(2.0), params, 0.25, key)
    next_b, value_b = instrument.sample(state, jnp.asarray(2.0), params, 0.25, key)

    assert jnp.allclose(value_a, value_b)
    assert jnp.allclose(next_a.reading, next_b.reading)


def test_chlorine_flow_sensor_clips_the_measured_range() -> None:
    """
    Keep a noisy flow measurement inside its declared physical range.
    The held sensor state stores the same value returned to the model.
    """
    instrument = FlowMeterInstrument()
    params = FlowMeterParams(jnp.asarray(0.0), jnp.asarray(100.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
    state = instrument.reset(jnp.asarray(75.0), jax.random.PRNGKey(0), params)

    next_state, measured = instrument.sample(state, jnp.asarray(120.0), params, 0.25, jax.random.PRNGKey(1))

    assert measured == 100.0
    assert next_state.held_value == measured


def test_ramp_pump_starts_from_its_configured_output() -> None:
    """The configured initial output participates in the first ramp-limited move."""
    instrument = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(0.0), jnp.asarray(8.0), jnp.asarray(10.0), jnp.asarray(3.0)
    )
    state = instrument.reset(params)

    _, realized = instrument.apply(state, jnp.asarray(8.0), params, jnp.asarray(0.25))

    assert realized == 5.5


def test_ramp_pump_can_be_off_below_its_minimum_running_output() -> None:
    """Keep zero as an off state while positive commands run at the minimum."""
    instrument = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(2.0),
        jnp.asarray(10.0),
        jnp.asarray(100.0),
    )
    state = instrument.reset(params)

    state, stopped = instrument.apply(state, jnp.asarray(0.0), params, jnp.asarray(1.0))
    _, running = instrument.apply(state, jnp.asarray(1.0), params, jnp.asarray(1.0))

    assert stopped == 0.0
    assert running == 2.0


def test_ramp_pump_restarts_when_one_ramp_step_is_below_stop_threshold() -> None:
    """Cross the stop threshold on startup instead of remaining off forever."""
    instrument = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(0.0),
        jnp.asarray(100.0),
        jnp.asarray(10.0),
        stop_output=jnp.asarray(5.0),
    )
    state = instrument.reset(params)

    state, output = instrument.apply(state, jnp.asarray(50.0), params, jnp.asarray(0.25))

    assert output == 5.0
    assert state.current_output == 5.0


def test_zero_minimum_pump_ramps_down_on_a_zero_command() -> None:
    """Preserve the configured ramp-down path when zero is a reachable output."""
    instrument = RampLimitedPump()
    params = RampPumpParams(
        jnp.asarray(0.0),
        jnp.asarray(100.0),
        jnp.asarray(10.0),
        initial_output=jnp.asarray(20.0),
    )
    state = instrument.reset(params)

    state, output = instrument.apply(state, jnp.asarray(0.0), params, jnp.asarray(0.25))

    assert output == 17.5
    assert state.current_output == 17.5


def test_chlorine_controller_supports_remote_setpoint_and_manual_hold() -> None:
    """
    Drive the remote setpoint through PI control and hold output in manual mode.
    The controller mode is a traced instrument parameter.
    """
    instrument = PIDLoopInstrument()
    params = PIDLoopParams(
        kp=jnp.asarray(1.0),
        ki=jnp.asarray(0.0),
        kd=jnp.asarray(0.0),
        feedforward=jnp.asarray(1.0),
        output_low=jnp.asarray(0.0),
        output_high=jnp.asarray(8.0),
        mode=jnp.asarray(1),
        local_setpoint=jnp.asarray(1.0),
    )
    state = instrument.reset(jax.random.PRNGKey(0), params)
    state, remote_output = instrument.update(state, jnp.asarray(1.0), jnp.asarray(2.0), params, jnp.asarray(0.25))
    manual_params = PIDLoopParams(
        kp=params.kp,
        ki=params.ki,
        kd=params.kd,
        feedforward=params.feedforward,
        output_low=params.output_low,
        output_high=params.output_high,
        mode=jnp.asarray(2),
        local_setpoint=params.local_setpoint,
    )

    _, held_output = instrument.update(state, jnp.asarray(5.0), jnp.asarray(0.0), manual_params, jnp.asarray(0.25))

    assert jnp.allclose(remote_output, jnp.asarray(2.0))
    assert jnp.allclose(held_output, remote_output)


def test_sampled_analyzer_holds_its_reading_between_samples() -> None:
    """A sampled analyzer reports a new value only when a sample time passes and holds it in between."""
    instrument = ResponseAnalyzerInstrument(order=0, sample_interval_h=0.06)
    params = ResponseAnalyzerParams(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(10.0), jnp.asarray(0.0), jnp.asarray(0.0))
    key = jax.random.PRNGKey(0)
    state = instrument.reset(jnp.asarray(1.0), key, params)

    readings = []
    for value in (2.0, 3.0, 4.0, 5.0):
        state, reading = instrument.sample(state, jnp.asarray(value), params, 0.02, key)
        readings.append(float(reading))

    assert readings == [1.0, 1.0, 4.0, 4.0]
