import jax.numpy as jnp
import pytest
from process_control.actuators.lagged import BSM1_KLA_ACTUATOR, LaggedActuator, LaggedActuatorParams, reset

MINUTE = 1.0 / 60.0


def test_bsm1_aeration_time_constant_matches_the_reference() -> None:
    """The two-stage BSM1 KLA lag uses T = T90 / 3.89 = 1.03 min."""
    assert BSM1_KLA_ACTUATOR.time_constant / MINUTE == pytest.approx(1.03, rel=2e-3)


def test_reset_starts_every_continuous_lag_stage_at_the_initial_output() -> None:
    """Initialize all lag stages at the same physical output before interval integration."""
    state = reset(jnp.asarray(5.0), BSM1_KLA_ACTUATOR)

    assert jnp.array_equal(state.stages, jnp.asarray((5.0, 5.0)))


def test_lagged_actuator_relaxes_its_first_stage_toward_the_clipped_command() -> None:
    """A command above the high limit drives the first stage toward the limit, not the command."""
    params = LaggedActuatorParams(t90=1.0, order=2, low=0.0, high=10.0)
    actuator = LaggedActuator(initial_output=0.0, params=params)
    state = actuator.reset(None)

    continuous = actuator.continuous_input("state", "signal", state, jnp.asarray(20.0), None)
    rates = continuous.derivative(state, jnp.asarray(20.0), None, {})

    assert rates.stages[0] == pytest.approx(10.0 / params.time_constant)
    assert rates.stages[1] == 0.0
