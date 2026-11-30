import jax
import jax.numpy as jnp
import pytest
from process_control.controllers.derivative import DerivativeParams, reset, step


def test_first_step_has_no_derivative_kick() -> None:
    """A reset derivative controller starts without a measurement kick.

    The initial output must not react to the first observed measurement.
    """
    state = reset(jax.random.key(0))

    state, derivative = step(state, jnp.array(3.0), DerivativeParams(kd=2.0), jnp.array(1.0))

    assert float(derivative) == pytest.approx(0.0)
    assert bool(state.initialized)


def test_derivative_action_opposes_measurement_change() -> None:
    """Measurement rise lowers derivative action and a fall raises it.

    The rate is measured from the prior sample over the configured interval.
    """
    params = DerivativeParams(kd=2.0)
    state = reset(jax.random.key(0))
    state, _ = step(state, jnp.array(3.0), params, jnp.array(1.0))

    state, rising = step(state, jnp.array(4.0), params, jnp.array(0.5))
    _, falling = step(state, jnp.array(3.0), params, jnp.array(0.5))

    assert float(rising) == pytest.approx(-4.0)
    assert float(falling) == pytest.approx(4.0)
