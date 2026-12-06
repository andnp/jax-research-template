"""Tests for the composed dosing sensor and actuator primitives."""

import jax
import jax.numpy as jnp
import pytest
from process_control.actuators.dosing_system import DosingSystemParams, DosingSystemState, actuate, reset, sense


class TestDosingSystemState:
    def test_reset_creates_sensor_and_actuator_state(self) -> None:
        """Reset initializes the sensor and pump without adding controller behavior."""
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))

        assert float(state.sensor.reading) == 7.0
        assert float(state.actuator_output) == 50.0


class TestDosingSensor:
    def test_supplied_measurement_bypasses_sensor_dynamics(self) -> None:
        """A flowsheet-provided sensor reading is accepted without a second sensor step."""
        state = DosingSystemState.create(jax.random.PRNGKey(0), initial_pv=7.0)
        sensor_state, measurement = sense(
            state,
            jnp.array(9.0),
            DosingSystemParams(sensor_noise_std=0.0),
            jnp.array(0.1),
            measured_pv=jnp.array(8.0),
        )

        assert float(measurement) == 8.0
        assert float(sensor_state.reading) == 8.0

    def test_sensor_response_smooths_a_step_change(self) -> None:
        """A finite sensor response time attenuates a sudden process change."""
        params = DosingSystemParams(sensor_noise_std=0.0, sensor_t90=1.0)
        state = DosingSystemState.create(jax.random.PRNGKey(0), initial_pv=7.0)
        _, measured = sense(state, jnp.array(10.0), params, jnp.array(0.02))

        assert float(measured) < 8.0


class TestDosingActuator:
    def test_ramp_limits_keep_asymmetric_rates(self) -> None:
        """The pump applies separate configured rates when rising and falling."""
        params = DosingSystemParams(output_min=0.0, output_max=100.0, max_ramp_up=2.0, max_ramp_down=4.0)
        state = DosingSystemState.create(jax.random.PRNGKey(0), initial_output=50.0)
        state, rising = actuate(state, jnp.array(100.0), params, jnp.array(0.5))
        _, falling = actuate(state, jnp.array(0.0), params, jnp.array(0.5))

        assert float(rising) == pytest.approx(51.0)
        assert float(falling) == pytest.approx(49.0)

    def test_startup_delay_holds_an_off_pump(self) -> None:
        """A starting pump remains off until its startup timer expires."""
        params = DosingSystemParams(output_min=0.0, output_max=100.0, startup_delay=0.5)
        state = DosingSystemState.create(jax.random.PRNGKey(0), initial_output=0.0)
        state, first = actuate(state, jnp.array(50.0), params, jnp.array(0.1))
        _, second = actuate(state, jnp.array(50.0), params, jnp.array(0.1))

        assert float(first) == pytest.approx(0.0)
        assert float(second) == pytest.approx(0.0)
