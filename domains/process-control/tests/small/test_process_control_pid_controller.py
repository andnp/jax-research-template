import jax.numpy as jnp
import pytest
from process_control.controllers.pid_controller import (
    PIDControllerParams,
    PIDControllerState,
    step_with_diagnostics,
)


def test_derivative_term_reacts_to_measurement_rise() -> None:
    """A rising measurement subtracts derivative action from the PID output.

    The proportional and integral terms are disabled to isolate the sign.
    """
    params = PIDControllerParams(
        kp=0.0,
        ki=0.0,
        kd=2.0,
        ff=5.0,
        output_min=0.0,
        output_max=10.0,
        max_integral=100.0,
    )
    state = PIDControllerState.create()
    state, first = step_with_diagnostics(
        state,
        jnp.array(4.0),
        jnp.array(5.0),
        params,
        jnp.array(1.0),
    )
    _, second = step_with_diagnostics(
        state,
        jnp.array(5.0),
        jnp.array(5.0),
        params,
        jnp.array(1.0),
    )

    assert float(first.saturated) == pytest.approx(5.0)
    assert float(second.saturated) == pytest.approx(3.0)


def test_pid_preserves_pi_behavior_when_derivative_is_zero() -> None:
    """A zero derivative gain leaves the PI output unchanged.

    The composite state still records the measurement for the next step.
    """
    params = PIDControllerParams(
        kp=2.0,
        ki=1.0,
        kd=0.0,
        ff=5.0,
        output_min=0.0,
        output_max=10.0,
        max_integral=100.0,
    )
    state, result = step_with_diagnostics(
        PIDControllerState.create(),
        jnp.array(4.0),
        jnp.array(5.0),
        params,
        jnp.array(1.0),
    )

    assert float(result.saturated) == pytest.approx(8.0)
    assert bool(state.derivative.initialized)


def test_derivative_term_respects_output_saturation() -> None:
    """Derivative action participates in PI saturation and anti-windup.

    A saturated high request must not accumulate integral error.
    """
    params = PIDControllerParams(
        kp=2.0,
        ki=1.0,
        kd=2.0,
        ff=5.0,
        output_min=0.0,
        output_max=10.0,
        max_integral=100.0,
    )
    state, _ = step_with_diagnostics(
        PIDControllerState.create(),
        jnp.array(0.0),
        jnp.array(10.0),
        params,
        jnp.array(1.0),
    )

    state, output = step_with_diagnostics(
        state,
        jnp.array(1.0),
        jnp.array(10.0),
        params,
        jnp.array(1.0),
    )

    assert float(output.raw) == pytest.approx(21.0)
    assert float(output.saturated) == pytest.approx(10.0)
    assert bool(output.is_saturated)
    assert float(state.pi.integral) == pytest.approx(0.0)
