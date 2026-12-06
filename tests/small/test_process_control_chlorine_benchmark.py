import json
from pathlib import Path

import jax
import jax.numpy as jnp
from process_control.actuators.ramp_limited import RampLimitedActuatorParams
from process_control.actuators.ramp_limited import reset as actuator_reset
from process_control.actuators.ramp_limited import step as actuator_step
from process_control.benchmarks.chlorine import (
    ChlorineBenchmarkConfig,
    direct_dosing,
    feedforward_dosing,
    make_chlorine_benchmark,
    supervisory_dosing,
)
from process_control.chemistry.demand_model import BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO
from process_control.control_slots.sources import Open
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState
from process_control.controllers.pi_controller import step as pi_step
from process_control.transport import Transport
from process_control.units.contact_basin import ContactBasinParams, ContactBasinState
from process_control.units.contact_basin import reset as basin_reset
from process_control.units.contact_basin import step as basin_step


class TestChlorineBenchmarkResetAndStep:
    def test_step_publishes_named_sensed_residual(self) -> None:
        """
        Expose the controller-visible residual independently of observation layout.

        The named signal must equal the sensed observation value for migration callers.
        """
        config = ChlorineBenchmarkConfig()
        reset_fn, step_fn = make_chlorine_benchmark(config)
        key = jax.random.PRNGKey(42)
        k1, k2 = jax.random.split(key)

        state, _ = reset_fn(k1)
        _new_state, observation, _reward, _done, info = step_fn(state, jnp.array(2.0), k2)

        assert jnp.allclose(info["sensed_residual"], observation[1])

    def test_reset_returns_state_and_obs(self) -> None:
        config = ChlorineBenchmarkConfig()
        reset_fn, _step_fn = make_chlorine_benchmark(config)
        key = jax.random.PRNGKey(42)

        state, obs = reset_fn(key)

        assert obs.shape == (4,)
        assert state.step_count == 0

    def test_step_returns_correct_shapes(self) -> None:
        config = ChlorineBenchmarkConfig()
        reset_fn, step_fn = make_chlorine_benchmark(config)
        key = jax.random.PRNGKey(42)
        k1, k2 = jax.random.split(key)

        state, _ = reset_fn(k1)
        action = jnp.array(2.0)
        new_state, obs, reward, _done, info = step_fn(state, action, k2)

        assert obs.shape == (4,)
        assert reward.shape == ()
        assert new_state.step_count == 1
        assert "pi_dose" not in info
        assert "outlet_residual" in info

    def test_multi_step_execution(self) -> None:
        config = ChlorineBenchmarkConfig()
        reset_fn, step_fn = make_chlorine_benchmark(config)
        key = jax.random.PRNGKey(0)
        k1, key = jax.random.split(key)
        state, _ = reset_fn(k1)

        for _ in range(10):
            k_step, key = jax.random.split(key)
            state, _obs, _reward, _done, _info = step_fn(state, jnp.array(2.5), k_step)

        assert state.step_count == 10


class TestChlorineBenchmarkDeterministic:
    def test_same_seed_same_trajectory(self) -> None:
        config = ChlorineBenchmarkConfig()
        reset_fn, step_fn = make_chlorine_benchmark(config)

        def run_trajectory(seed: int) -> tuple[list[jax.Array], list[jax.Array]]:
            key = jax.random.PRNGKey(seed)
            k1, key = jax.random.split(key)
            state, obs0 = reset_fn(k1)
            observations = [obs0]
            rewards = []
            for _ in range(5):
                k_step, key = jax.random.split(key)
                state, obs, reward, _, _ = step_fn(state, jnp.array(2.0), k_step)
                observations.append(obs)
                rewards.append(reward)
            return observations, rewards

        obs_a, rew_a = run_trajectory(123)
        obs_b, rew_b = run_trajectory(123)

        for a, b in zip(obs_a, obs_b, strict=True):
            assert jnp.allclose(a, b)
        for a, b in zip(rew_a, rew_b, strict=True):
            assert jnp.allclose(a, b)


def test_dosing_drives_match_the_legacy_output_trace() -> None:
    """Preserve observations, rewards, and public records for each legacy dosing drive."""
    expected = json.loads(
        (Path(__file__).parents[1] / "fixtures/control_slot_legacy/chlorine.json").read_text()
    )
    actions = (1.25, 2.0, 3.5, 5.75, 7.25, 4.0)

    defaults = ChlorineBenchmarkConfig()
    cases = (
        (0, ChlorineBenchmarkConfig(dosing=direct_dosing(defaults))),
        (
            1,
            ChlorineBenchmarkConfig(
                dosing=supervisory_dosing(defaults, Open("residual_setpoint", 0.0, 8.0))
            ),
        ),
        (2, ChlorineBenchmarkConfig(dosing=feedforward_dosing(defaults, Open("dose_residual", 0.0, 8.0)))),
    )
    for mode, config in cases:
        reset_fn, step_fn = make_chlorine_benchmark(config)
        state, _ = reset_fn(jax.random.PRNGKey(41))
        key = jax.random.PRNGKey(42)
        actual = []
        for action in actions:
            key, step_key = jax.random.split(key)
            state, observation, reward, _, info = step_fn(state, jnp.asarray(action), step_key)
            actual.append(
                {
                    "observation": observation.tolist(),
                    "reward": float(reward),
                    "info": {name: float(value) for name, value in info.items()},
                }
            )

        assert actual == expected[str(mode)]


def _outlet_trajectory(config: ChlorineBenchmarkConfig, dose: float, n_steps: int = 60) -> list[float]:
    reset_fn, step_fn = make_chlorine_benchmark(config)
    step_fn = jax.jit(step_fn)
    key = jax.random.PRNGKey(0)
    k1, key = jax.random.split(key)
    state, _ = reset_fn(k1)
    outlets = []
    for _ in range(n_steps):
        k_step, key = jax.random.split(key)
        state, _obs, _reward, _done, info = step_fn(state, jnp.array(dose), k_step)
        outlets.append(float(info["outlet_residual"]))
    return outlets


def _first_step_at_fraction(trajectory: list[float], fraction: float) -> int:
    target = fraction * trajectory[-1]
    return next(i for i, value in enumerate(trajectory) if value >= target)


class TestChlorineContactChainLength:
    def test_longer_chain_delays_outlet_response(self) -> None:
        """
        Splitting the same 400 m³ basin into 20 segments must delay the outlet response to a dose step.

        Dose 5.5 mg/L settles near the 1.5 mg/L target, so each run is judged against its own steady state.
        Noise and drift are disabled so the only difference between runs is the contact-chain length.
        """
        quiet = dict(
            flow_noise_std=0.0,
            residual_noise_std=0.0,
            residual_drift_std_per_sqrt_h=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
        default_outlets = _outlet_trajectory(ChlorineBenchmarkConfig(**quiet), dose=5.5)
        long_outlets = _outlet_trajectory(
            ChlorineBenchmarkConfig(basin_volume=400.0, basin_segments=20, **quiet),
            dose=5.5,
        )

        assert default_outlets[-1] > 1.0
        assert _first_step_at_fraction(long_outlets, 0.1) > _first_step_at_fraction(default_outlets, 0.1)


class TestContactBasinAdvection:
    def test_dose_appears_at_outlet(self) -> None:
        params = ContactBasinParams(total_volume=100.0, n_segments=5, tau=1000.0)
        key = jax.random.PRNGKey(0)
        state = basin_reset(params, key)
        dt = jnp.array(1.0)

        dosed_transport = Transport.create(flow=20.0, chlorine_residual=5.0, demand=0.0)
        zero_transport = Transport.create(flow=20.0, chlorine_residual=0.0, demand=0.0)

        state, _ = basin_step(state, dosed_transport, params, dt, key)

        max_outlet = 0.0
        for _ in range(20):
            state, outlet = basin_step(state, zero_transport, params, dt, key)
            max_outlet = max(max_outlet, float(outlet))

        assert max_outlet > 0.1


class TestContactBasinAmmoniaAttribution:
    def test_organic_only_demand_does_not_consume_ammonia(self) -> None:
        """Chlorine consumed to satisfy organic/turbidity demand must not deplete ammonia."""
        params = ContactBasinParams(total_volume=100.0, n_segments=1, tau=1.0, bulk_decay_rate=0.0)
        key = jax.random.PRNGKey(0)
        # chlorine=5, demand=2 (all organic; ammonia=0), ammonia=0
        state = ContactBasinState(segments=jnp.array([[5.0, 2.0, 0.0, 0.0, 0.0]]))
        zero_transport = Transport.create(flow=0.0, chlorine_residual=0.0, demand=0.0)

        state, _ = basin_step(state, zero_transport, params, jnp.array(0.5), key)

        assert float(state.segments[0, 2]) == 0.0

    def test_ammonia_demand_consumes_proportional_ammonia(self) -> None:
        """When demand is entirely ammonia-derived, all consumption is attributed to ammonia."""
        params = ContactBasinParams(total_volume=100.0, n_segments=1, tau=1.0, bulk_decay_rate=0.0)
        key = jax.random.PRNGKey(0)
        ammonia = 1.0
        # Demand is pure ammonia-derived breakpoint demand, without organics/turbidity.
        state = ContactBasinState(
            segments=jnp.array([[10.0, ammonia * BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO, ammonia, 0.0, 0.0]])
        )
        zero_transport = Transport.create(flow=0.0, chlorine_residual=0.0, demand=0.0)

        state, _ = basin_step(state, zero_transport, params, jnp.array(0.5), key)

        consumed = 10.0 - float(state.segments[0, 0])
        expected_ammonia = ammonia - consumed / BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO
        assert jnp.allclose(state.segments[0, 2], expected_ammonia, atol=1e-5)


class TestContactBasinSubstepGuard:
    def test_large_flow_volume_does_not_lose_mass(self) -> None:
        """flow*dt exceeding a segment's volume must fully flush the basin, not clip and strand mass."""
        params = ContactBasinParams(total_volume=10.0, n_segments=5, tau=1000.0, bulk_decay_rate=0.0)
        key = jax.random.PRNGKey(0)
        state = ContactBasinState.create(params.n_segments)
        # element_volume = 2; flow*dt = 20 spans all 5 segments in one call.
        inlet = Transport.create(flow=20.0, chlorine_residual=5.0, demand=0.0)

        state, outlet = basin_step(state, inlet, params, jnp.array(1.0), key)

        assert jnp.allclose(state.segments[:, 0], 5.0)
        assert jnp.allclose(outlet, 5.0)

    def test_outlet_residual_is_post_transport(self) -> None:
        """The returned outlet must reflect this step's transport, not the pre-transport segment."""
        params = ContactBasinParams(total_volume=10.0, n_segments=1, tau=1000.0, bulk_decay_rate=0.0)
        key = jax.random.PRNGKey(0)
        state = ContactBasinState(segments=jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0]]))
        inlet = Transport.create(flow=10.0, chlorine_residual=3.0, demand=0.0)

        state, outlet = basin_step(state, inlet, params, jnp.array(1.0), key)

        assert jnp.allclose(outlet, state.segments[-1, 0])
        assert float(outlet) > 0.0


class TestActuatorSaturation:
    def test_dose_clamped_to_max(self) -> None:
        params = RampLimitedActuatorParams(max_output=5.0, min_output=0.0, max_ramp_rate=100.0)
        key = jax.random.PRNGKey(0)
        state = actuator_reset(key)
        dt = jnp.array(1.0)

        _, realized = actuator_step(state, jnp.array(10.0), params, dt)

        assert jnp.allclose(realized, jnp.array(5.0))

    def test_dose_clamped_to_min(self) -> None:
        params = RampLimitedActuatorParams(max_output=5.0, min_output=0.5, max_ramp_rate=100.0)
        key = jax.random.PRNGKey(0)
        state = actuator_reset(key)
        dt = jnp.array(1.0)

        _, realized = actuator_step(state, jnp.array(-1.0), params, dt)

        assert jnp.allclose(realized, jnp.array(0.5))

    def test_ramp_rate_limiting(self) -> None:
        params = RampLimitedActuatorParams(max_output=5.0, min_output=0.0, max_ramp_rate=1.0)
        key = jax.random.PRNGKey(0)
        state = actuator_reset(key)
        dt = jnp.array(1.0)

        _new_state, realized = actuator_step(state, jnp.array(5.0), params, dt)

        assert jnp.allclose(realized, jnp.array(1.0))


class TestPIControllerTracksSetpoint:
    def test_converges_toward_setpoint(self) -> None:
        params = PIControllerParams(
            kp=0.1, ki=0.1, ff=3.0,
            output_min=0.0, output_max=10.0,
            max_integral=100.0,
        )
        state = PIControllerState.create()
        dt = jnp.array(0.25)
        setpoint = jnp.array(1.5)
        measurement = jnp.array(0.5)

        outputs = []
        for _ in range(20):
            state, output = pi_step(state, measurement, setpoint, params, dt)
            outputs.append(float(output))

        assert outputs[-1] > outputs[0]
        assert state.integral > 0.0


class TestJITCompatibility:
    def test_step_is_jittable(self) -> None:
        config = ChlorineBenchmarkConfig()
        reset_fn, step_fn = make_chlorine_benchmark(config)

        jit_step = jax.jit(step_fn)

        key = jax.random.PRNGKey(99)
        k1, k2 = jax.random.split(key)
        state, _ = reset_fn(k1)
        action = jnp.array(2.0)

        new_state, obs, _reward, _done, _info = jit_step(state, action, k2)

        assert obs.shape == (4,)
        assert new_state.step_count == 1
