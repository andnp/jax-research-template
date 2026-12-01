import jax
import jax.numpy as jnp
import pytest
from process_control.actuators.dosing_system import (
    DIRECT,
    FEEDFORWARD,
    DosingSystemParams,
    DosingSystemState,
    reset,
    step,
)


class TestDosingSystem:
    def test_reset_creates_valid_state(self) -> None:
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        assert float(state.sensor.reading) == 7.0
        assert float(state.actuator_output) == 50.0
        assert float(state.pi_integral) == 0.0
        assert float(state.sensor.drift_bias) == 0.0

    @pytest.mark.parametrize("weight", [1.0, 0.4])
    def test_reset_rests_at_feedforward_on_the_base_setpoint(self, weight: float) -> None:
        params = DosingSystemParams(
            base_setpoint=650.0, sensor_noise_std=0.0, sensor_drift_std_per_sqrt_h=0.0, kp=0.12, ki=0.18, ff=16.0, setpoint_weight=weight
        )
        state = reset(650.0, 16.0, jax.random.PRNGKey(0), params)

        _, _, _, pi_out = step(state, jnp.array(650.0), jnp.array(650.0), params, jnp.array(0.0), jax.random.PRNGKey(1), measured_pv=jnp.array(650.0))

        assert float(pi_out) == pytest.approx(16.0, abs=1e-3)

    def test_step_returns_correct_shapes(self) -> None:
        params = DosingSystemParams()
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        new_state, sensed, pump, pi_out = step(state, jnp.array(9.5), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert sensed.shape == ()
        assert pump.shape == ()
        assert pi_out.shape == ()
        assert new_state.sensor.reading.shape == ()

    def test_pi_drives_pump_toward_setpoint(self) -> None:
        """When true PV is below setpoint, PI should ramp pump up."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=5.0, ki=1.0, ff=0.0, output_min=0.0, output_max=125.0,
            max_integral=200.0, max_ramp_up=1000.0, max_ramp_down=1000.0,
        )
        state = reset(5.0, 0.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        # Setpoint=9.5, PV=5.0, large error → pump should increase
        new_state, _, pump, _ = step(state, jnp.array(9.5), jnp.array(5.0), params, dt, jax.random.PRNGKey(1))
        assert float(pump) > 10.0  # PI drives pump up from 0

    def test_ramp_limiting_constrains_pump_changes(self) -> None:
        """Pump speed changes should be limited by max_ramp_rate."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=100.0, ki=0.0, ff=0.0, output_min=0.0, output_max=125.0,
            max_integral=200.0, max_ramp_up=10.0, max_ramp_down=10.0,  # 10 units/hour
        )
        state = reset(5.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.1)  # 0.1 hour

        # Huge kp drives command to max, but ramp limits to 10*0.1=1 unit change
        new_state, _, pump, _ = step(state, jnp.array(9.5), jnp.array(5.0), params, dt, jax.random.PRNGKey(1))
        assert abs(float(pump) - 51.0) < 0.01

    def test_ramp_limits_keep_asymmetric_rates(self) -> None:
        """Upward and downward commands use their respective configured rates.

        This protects the distinction between pump acceleration and coast-down.
        """
        params = DosingSystemParams(
            control_mode=DIRECT,
            output_min=0.0,
            output_max=100.0,
            max_ramp_up=2.0,
            max_ramp_down=4.0,
        )
        state = reset(0.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.5)

        state, _, rising, _ = step(state, jnp.array(100.0), jnp.array(0.0), params, dt, jax.random.PRNGKey(1))
        _, _, falling, _ = step(state, jnp.array(0.0), jnp.array(0.0), params, dt, jax.random.PRNGKey(2))

        assert float(rising) == pytest.approx(51.0)
        assert float(falling) == pytest.approx(49.0)

    def test_startup_delay_still_holds_the_pump_off(self) -> None:
        """The caller startup policy suppresses a command before ramp limiting.

        The shared actuator must still see the effective off command.
        """
        params = DosingSystemParams(
            control_mode=DIRECT,
            output_min=0.0,
            output_max=100.0,
            startup_delay=0.5,
        )
        state = reset(0.0, 0.0, jax.random.PRNGKey(0))

        state, _, first, _ = step(state, jnp.array(50.0), jnp.array(0.0), params, jnp.array(0.1), jax.random.PRNGKey(1))
        _, _, second, _ = step(state, jnp.array(50.0), jnp.array(0.0), params, jnp.array(0.1), jax.random.PRNGKey(2))

        assert float(first) == pytest.approx(0.0)
        assert float(second) == pytest.approx(0.0)

    def test_sensor_t90_smooths_readings(self) -> None:
        """Sensor lag should smooth out sudden PV changes."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=-jnp.log(10.0) * 0.02 / jnp.log(0.95), sensor_drift_std_per_sqrt_h=0.0,
            kp=0.0, ki=0.0, ff=50.0,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        # True PV jumps to 10.0, but sensor should lag behind
        _, sensed, _, _ = step(state, jnp.array(9.5), jnp.array(10.0), params, dt, jax.random.PRNGKey(1))
        assert float(sensed) < 8.0  # should be close to 7.0 due to 0.95 lag

    def test_sensor_t90_matches_the_discrete_step_response(self) -> None:
        """The configured T90 preserves the former per-step response at the configured interval."""
        coefficient = 0.75
        params = DosingSystemParams(
            sensor_noise_std=0.0,
            sensor_t90=-jnp.log(10.0) * 0.1 / jnp.log(coefficient),
            sensor_drift_std_per_sqrt_h=0.0,
            kp=0.0,
            ki=0.0,
        )
        state = reset(0.0, 50.0, jax.random.PRNGKey(0))

        _, sensed, _, _ = step(state, jnp.array(1.0), jnp.array(1.0), params, jnp.array(0.1), jax.random.PRNGKey(1))

        assert jnp.allclose(sensed, 1.0 - coefficient)

    def test_ideal_params_pass_through(self) -> None:
        """Zero noise, zero lag, high gains → pump closely tracks command."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=10.0, ki=0.0, ff=0.0, output_min=0.0, output_max=125.0,
            max_integral=200.0, max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(9.5, 0.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        # PV matches setpoint exactly → error=0 → pump=ff=0
        _, sensed, pump, _ = step(state, jnp.array(9.5), jnp.array(9.5), params, dt, jax.random.PRNGKey(1))
        assert abs(float(sensed) - 9.5) < 0.01
        assert abs(float(pump) - 0.0) < 0.01

    def test_integrator_accumulates_persistent_error(self) -> None:
        """Sustained error should cause integrator to wind up."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=0.0, ki=10.0, ff=0.0, output_min=0.0, output_max=125.0,
            max_integral=200.0, max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(5.0, 0.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.1)

        # Run 20 steps with constant error of 4.5
        for i in range(20):
            state, _, pump, _ = step(state, jnp.array(9.5), jnp.array(5.0), params, dt, jax.random.PRNGKey(i))

        # Integral should have accumulated: 4.5 * 0.1 * 20 = 9.0
        # Pump = ki * integral = 10 * 9.0 = 90.0
        assert float(pump) > 50.0  # substantial pump output from integral

    def test_jit_compatible(self) -> None:
        params = DosingSystemParams()
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        def step_fn(s: DosingSystemState, sp: jax.Array, pv: jax.Array, k: jax.Array):
            return step(s, sp, pv, params, dt, k)

        jitted = jax.jit(step_fn)
        new_state, sensed, pump, pi_out = jitted(state, jnp.array(9.5), jnp.array(7.0), jax.random.PRNGKey(1))
        assert sensed.shape == ()
        assert pump.shape == ()
        assert pi_out.shape == ()

    def test_pid_derivative_term_is_used_when_configured(self) -> None:
        params = DosingSystemParams(
            sensor_noise_std=0.0,
            sensor_t90=0.0,
            sensor_drift_std_per_sqrt_h=0.0,
            kp=0.0,
            ki=0.0,
            kd=2.0,
            ff=5.0,
            output_min=0.0,
            output_max=10.0,
            max_ramp_up=1e6,
            max_ramp_down=1e6,
        )
        state = reset(4.0, 5.0, jax.random.PRNGKey(0))
        dt = jnp.array(1.0)

        state, _, first, _ = step(
            state,
            jnp.array(5.0),
            jnp.array(4.0),
            params,
            dt,
            jax.random.PRNGKey(1),
        )
        _, _, second, _ = step(
            state,
            jnp.array(5.0),
            jnp.array(5.0),
            params,
            dt,
            jax.random.PRNGKey(2),
        )

        assert float(first) == pytest.approx(5.0)
        assert float(second) == pytest.approx(3.0)


class TestManualOutput:
    def test_manual_output_overrides_the_controller_then_transfers_bumplessly(self) -> None:
        """A manual output drives the pump, and the controller resumes from it rather than from its own wound-up integral."""
        params = DosingSystemParams(
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=2.0, ki=1.0, ff=10.0, output_min=0.0, output_max=125.0, max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 10.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.1)

        state, _, manual_pump, _ = step(state, jnp.array(7.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1), manual=True, manual_output=40.0)
        _, _, resumed_pump, _ = step(state, jnp.array(7.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(2))

        assert float(manual_pump) == pytest.approx(40.0)
        assert float(resumed_pump) == pytest.approx(40.0)


class TestDirectMode:
    """DIRECT mode: action IS the raw pump command, PI runs as sidecar."""

    def test_action_directly_sets_pump(self) -> None:
        params = DosingSystemParams(
            control_mode=DIRECT,
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        # Action = 80.0 → pump should go to 80.0 (no ramp limit)
        _, _, pump, pi_out = step(state, jnp.array(80.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert abs(float(pump) - 80.0) < 0.01
        assert jnp.isfinite(pi_out)

    def test_pi_output_independent_of_action(self) -> None:
        """In DIRECT mode, PI runs with base_setpoint, not the action."""
        params = DosingSystemParams(
            control_mode=DIRECT, base_setpoint=9.0,
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=1.0, ki=0.0, ff=0.0,
            max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        # Two different actions should produce the same PI output
        _, _, _, pi1 = step(state, jnp.array(30.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        _, _, _, pi2 = step(state, jnp.array(90.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert jnp.isclose(pi1, pi2)


class TestFeedforwardMode:
    """FEEDFORWARD mode: RL action is a delta added to the PI output."""

    def test_zero_delta_matches_pi_output(self) -> None:
        """With delta=0, pump should equal the PI output."""
        params = DosingSystemParams(
            control_mode=FEEDFORWARD, base_setpoint=9.0,
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=1.0, ki=0.0, ff=50.0,
            max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        _, _, pump, pi_out = step(state, jnp.array(0.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert abs(float(pump) - float(pi_out)) < 0.01

    def test_positive_delta_increases_pump(self) -> None:
        params = DosingSystemParams(
            control_mode=FEEDFORWARD, base_setpoint=9.0,
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=1.0, ki=0.0, ff=50.0,
            max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        _, _, pump_zero, _ = step(state, jnp.array(0.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        _, _, pump_pos, _ = step(state, jnp.array(10.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert float(pump_pos) > float(pump_zero)

    def test_negative_delta_decreases_pump(self) -> None:
        params = DosingSystemParams(
            control_mode=FEEDFORWARD, base_setpoint=9.0,
            sensor_noise_std=0.0, sensor_t90=0.0, sensor_drift_std_per_sqrt_h=0.0,
            kp=1.0, ki=0.0, ff=50.0,
            max_ramp_up=1e6, max_ramp_down=1e6,
        )
        state = reset(7.0, 50.0, jax.random.PRNGKey(0))
        dt = jnp.array(0.02)

        _, _, pump_zero, _ = step(state, jnp.array(0.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        _, _, pump_neg, _ = step(state, jnp.array(-10.0), jnp.array(7.0), params, dt, jax.random.PRNGKey(1))
        assert float(pump_neg) < float(pump_zero)
