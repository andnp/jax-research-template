from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.disturbances.generator import DisturbanceSpec
from process_control.disturbances.types import DISTURBANCE_RAIN_STORM
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle
from process_control.units.holdup import HoldupParams
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.equalization_tank import (
    EqualizationScenarioState,
    EqualizationTankConfig,
    make_equalization_environment,
)

# A finite storm mean whose sampled float32 inflow overflows to inf, so the interval it lands in is invalid.
OVERFLOWING_MAGNITUDE = float(jnp.finfo(jnp.float32).max)


def _state_with_rain_storm(
    state: EnvState[Handle, EqualizationScenarioState], magnitude: float, duration: int
) -> EnvState[Handle, EqualizationScenarioState]:
    disturbance_state = state.scenario_state.disturbance_state
    disturbance_state = replace(
        disturbance_state,
        remaining_steps=disturbance_state.remaining_steps.at[0].set(duration),
        magnitudes=disturbance_state.magnitudes.at[0].set(magnitude),
        type_ids=disturbance_state.type_ids.at[0].set(DISTURBANCE_RAIN_STORM),
        active_magnitudes=disturbance_state.active_magnitudes.at[1].set(magnitude),
    )
    return replace(
        state,
        scenario_state=replace(state.scenario_state, disturbance_state=disturbance_state),
    )


def test_equalization_environment_runs_under_jit_vmap_and_scan() -> None:
    """The benchmark composes the bound model through the standard JAX transforms."""
    env = make_equalization_environment(
        EqualizationTankConfig(level_noise_std=0.0, diurnal_amplitude=0.0, demand_noise_std=0.0, drift_scale=0.0)
    )
    params = env.default_params()
    key = jax.random.key(4)
    observation, state = env.reset(key, params)

    compiled = jax.jit(env.step)
    next_observation, next_state, reward, done, info = compiled(
        key, state, jnp.asarray((75.0,)), params
    )
    def duplicate_state(value: jax.Array) -> jax.Array:
        return jnp.stack((value, value))

    batched_states = jax.tree.map(duplicate_state, state)
    batched_keys = jax.random.split(jax.random.key(5), 2)
    batched = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))(
        batched_keys, batched_states, jnp.full((2, 1), 75.0), params
    )

    def scan_step(carry: EnvState[Handle, EqualizationScenarioState], index: jax.Array):
        result = env.step(jax.random.fold_in(key, index), carry, jnp.asarray((75.0,)), params)
        return result[1], result[0]

    def scan_rollout(initial: EnvState[Handle, EqualizationScenarioState]):
        return jax.lax.scan(scan_step, initial, jnp.arange(2))

    _, scanned = jax.jit(scan_rollout)(state)

    assert observation.shape == (4,)
    assert next_observation.shape == (4,)
    assert jnp.isfinite(reward)
    assert not bool(done)
    assert bool(info["plant_valid"])
    assert "level" not in info
    assert "outlet_flow" not in info
    assert "measured_level" in info
    assert "realized_outlet" in info
    assert batched[0].shape == (2, 4)
    assert scanned.shape == (2, 4)
    assert int(next_state.time_index) == 1


def test_equalization_parameter_draws_are_keyed_and_affect_pump_response() -> None:
    """The scenario key draws traced model parameters once for each new episode."""
    env = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
            parameter_draw_scale=0.5,
        )
    )
    params = env.default_params()
    first_observation, first_state = env.reset(jax.random.key(10), params)
    repeated_observation, repeated_state = env.reset(jax.random.key(10), params)
    other_observation, other_state = env.reset(jax.random.key(11), params)

    first_step = env.step(jax.random.key(12), first_state, jnp.asarray((150.0,)), params)
    repeated_step = env.step(jax.random.key(12), repeated_state, jnp.asarray((150.0,)), params)
    other_step = env.step(jax.random.key(12), other_state, jnp.asarray((150.0,)), params)

    assert jnp.array_equal(first_observation, repeated_observation)
    assert jnp.array_equal(first_observation, other_observation)
    assert not jnp.array_equal(first_state.scenario_state.parameter_draw, other_state.scenario_state.parameter_draw)
    assert jnp.array_equal(first_step[0], repeated_step[0])
    assert not jnp.array_equal(first_step[0][1], other_step[0][1])
    assert first_step[4]["unmet_outlet_flow"] == 0.0
    assert other_step[4]["unmet_outlet_flow"] == 0.0


def test_equalization_reward_matches_named_costs() -> None:
    """Reported reward matches an independently calculated physical cost formula.

    The expected cost uses observed quantities and the public configuration directly.
    """
    config = EqualizationTankConfig(
        level_noise_std=0.0,
        diurnal_amplitude=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    env = make_equalization_environment(
        config
    )
    params = env.default_params()
    _, state = env.reset(jax.random.key(90), params)
    _, _, reward, _, info = env.step(jax.random.key(91), state, jnp.asarray((75.0,)), params)
    outlet = info["realized_outlet"]
    level_fraction = (info["measured_level"] - config.tank_min_level) / (
        config.tank_max_level - config.tank_min_level
    )
    band_excursion = jnp.maximum(0.15 - level_fraction, 0.0) + jnp.maximum(level_fraction - 0.85, 0.0)
    expected = -(
        ((outlet - state.scenario_state.previous_outlet_flow) / (config.pump_max_ramp_rate * config.dt)) ** 2
        + ((outlet - config.mean_flow) / config.mean_flow) ** 2
        + config.level_band_weight * band_excursion**2
        + config.overflow_penalty * (info["overflow_flow"] / config.pump_max_flow) ** 2
        + config.unmet_outlet_penalty * (info["unmet_outlet_flow"] / config.pump_max_flow) ** 2
    )

    assert jnp.allclose(reward, expected)


def test_equalization_continues_past_old_episode_boundary() -> None:
    """The former episode boundary no longer truncates the continuing task."""
    env = make_equalization_environment(EqualizationTankConfig(level_noise_std=0.0))
    params = env.default_params()
    key = jax.random.key(90)
    _, state = env.reset(jax.random.key(89), params)

    observation, next_state, reward, done, info = env.step(key, state, jnp.asarray((75.0,)), params)

    assert not bool(done)
    assert bool(jnp.isfinite(observation).all())
    assert int(next_state.time_index) == int(state.time_index) + 1
    assert not jnp.array_equal(observation, state.scenario_state.last_observation)
    assert bool(jnp.isfinite(reward))


def test_equalization_held_failure_continues_mid_decision() -> None:
    """A non-finite exogenous input holds later decision intervals and returns finite telemetry.

    A two-interval decision verifies the failed first interval prevents the second advance. Only non-finite
    inputs are invalid; a finite value outside its declared range is reported but still advances the plant.
    """
    env = make_equalization_environment(
        EqualizationTankConfig(
            decision_intervals=2,
            disturbance_specs=(DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.0, 0.001, 1.0),),
            level_noise_std=0.0,
        )
    )
    params = env.default_params()
    _, state = env.reset(jax.random.key(91), params)
    state = _state_with_rain_storm(state, magnitude=float("nan"), duration=3)

    observation, _, reward, done, info = env.step(
        jax.random.key(92), state, jnp.asarray((75.0,)), params
    )

    assert not bool(done)
    assert bool(info["held_last_good"])
    assert not bool(info["exogenous_valid"])
    assert bool(jnp.isfinite(observation).all())
    assert bool(jnp.isfinite(info["true_level"]))
    assert bool(jnp.isfinite(reward))


def test_equalization_minimum_interlock_keeps_episode_running() -> None:
    """The minimum wet interlock starves the outlet to the inflow while the episode continues.

    The pump remains commanded above the supply after the tank reaches its lower boundary, so unmet demand is penalized.
    """
    env = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            min_flow=0.0,
            max_flow=150.0,
            mean_flow=0.1,
            tank_min_level=2.49,
            tank_max_level=2.5,
            pump_max_ramp_rate=1.0,
        )
    )
    params = env.default_params()
    _, state = env.reset(jax.random.key(93), params)
    key = jax.random.key(94)

    def scan_step(carry: EnvState[Handle, EqualizationScenarioState], index: jax.Array):
        _, next_state, _, done, info = env.step(
            jax.random.fold_in(key, index), carry, jnp.asarray((150.0,)), params
        )
        return next_state, (
            done,
            info["integration_status"],
            info["realized_outlet"],
            info["unmet_outlet_flow"],
        )

    def scan_rollout(initial: EnvState[Handle, EqualizationScenarioState]):
        return jax.lax.scan(scan_step, initial, jnp.arange(40))

    next_state, (done, statuses, realized_outlet, unmet_outlet) = jax.jit(scan_rollout)(state)

    assert not bool(jnp.any(done))
    assert bool(jnp.all(statuses == AdvanceStatus.SUCCESS))
    assert int(next_state.time_index) == 40
    assert bool(jnp.any((realized_outlet < 150.0) & (unmet_outlet > 0.0)))


def test_equalization_observations_stay_inside_space_during_rain_storm() -> None:
    """Observation bounds include the full inlet-flow sensor range under disturbance.

    Every observation from a sustained rain-storm rollout must belong to its declared space.
    """
    env = make_equalization_environment(
        EqualizationTankConfig(
            disturbance_specs=(DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.0, 10.0, 8.0),),
            level_noise_std=0.0,
        )
    )
    params = env.default_params()
    _, state = env.reset(jax.random.key(95), params)
    state = _state_with_rain_storm(state, magnitude=10.0, duration=9)
    key = jax.random.key(96)

    def scan_step(carry: EnvState[Handle, EqualizationScenarioState], index: jax.Array):
        observation, next_state, _, _, _ = env.step(
            jax.random.fold_in(key, index), carry, jnp.asarray((75.0,)), params
        )
        return next_state, observation

    def scan_rollout(initial: EnvState[Handle, EqualizationScenarioState]):
        return jax.lax.scan(scan_step, initial, jnp.arange(8))

    _, observations = jax.jit(scan_rollout)(state)

    assert bool(jnp.all(jax.vmap(env.observation_space.contains)(observations)))


def test_equalization_proportional_outlet_holds_target_level() -> None:
    """A proportional outlet policy reaches and holds the benchmark target band.

    The policy reads only the public normalized observation across a long rollout.
    """
    env = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    params = env.default_params()
    key = jax.random.key(97)
    observation, state = env.reset(key, params)

    def scan_step(
        carry: tuple[EnvState[Handle, EqualizationScenarioState], jax.Array], _unused: None
    ):
        current_state, current_observation = carry
        level = current_observation[0] * env.config.tank_max_level
        action = jnp.asarray((75.0,)) + 40.0 * (level - params.constants["target_level"])
        step_result = env.step(
            jax.random.fold_in(key, current_state.time_index), current_state, action, params
        )
        next_observation, next_state, _, _, info = step_result
        return (next_state, next_observation), info["measured_level"]

    def scan_rollout(
        initial: tuple[EnvState[Handle, EqualizationScenarioState], jax.Array]
    ):
        return jax.lax.scan(scan_step, initial, None, length=4000)

    _, levels = jax.jit(scan_rollout)((state, observation))
    target_level = env.config.target_level_fraction * env.config.tank_max_level

    assert float(jnp.abs(jnp.mean(levels[-500:]) - target_level)) < 0.3


def test_equalization_rejects_invalid_reward_configuration() -> None:
    """Reward weights, level bands, and pump rate limits are validated at construction.

    Every constructor call violates one public configuration invariant.
    """
    with pytest.raises(ValueError):
        EqualizationTankConfig(flow_rate_weight=-1.0)
    with pytest.raises(ValueError):
        EqualizationTankConfig(level_band_weight=-0.1)
    with pytest.raises(ValueError):
        EqualizationTankConfig(level_band_low=0.9, level_band_high=0.1)
    with pytest.raises(ValueError):
        EqualizationTankConfig(level_band_high=1.5)
    with pytest.raises(ValueError):
        EqualizationTankConfig(pump_max_ramp_rate=0.0)
    with pytest.raises(ValueError):
        EqualizationTankConfig(unmet_outlet_penalty=-0.1)


def test_equalization_x64_keeps_observations_in_the_declared_dtype() -> None:
    """Reset and step observations remain float32 when x64 plant calculations are enabled."""
    with jax.enable_x64(True):
        env = make_equalization_environment(EqualizationTankConfig(level_noise_std=0.0))
        params = env.default_params()
        observation, state = env.reset(jax.random.key(101), params)
        step = jax.jit(env.step)(jax.random.key(102), state, jnp.asarray((75.0,)), params)

    assert observation.dtype == env.observation_space.dtype
    assert step[0].dtype == env.observation_space.dtype


def test_equalization_held_first_interval_continues_with_zero_reward() -> None:
    """An invalid first interval reports held telemetry and continues without charging a reward."""
    env = make_equalization_environment(EqualizationTankConfig(level_noise_std=0.0))
    params = env.default_params()
    reset_observation, state = env.reset(jax.random.key(103), params)

    observation, _, reward, done, info = env.step(jax.random.key(104), state, jnp.asarray((jnp.nan,)), params)

    assert not bool(done)
    assert bool(info["held_last_good"])
    assert reward == 0.0
    assert jnp.array_equal(observation, reset_observation)
    assert info["flow_deviation_penalty"] == 0.0
    assert jnp.isfinite(info["true_level"])


def test_equalization_held_later_interval_keeps_only_valid_reward_and_metrics() -> None:
    """A failed second interval neither duplicates reward nor replaces valid telemetry."""
    reference = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    failed = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
            decision_intervals=2,
            disturbance_specs=(DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.5, OVERFLOWING_MAGNITUDE, 1.0),),
        )
    )
    key = jax.random.PRNGKey(3)
    reference_params = reference.default_params()
    failed_params = failed.default_params()
    _, reference_state = reference.reset(key, reference_params)
    _, failed_state = failed.reset(key, failed_params)

    expected = reference.step(key, reference_state, jnp.asarray((75.0,)), reference_params)
    actual = failed.step(key, failed_state, jnp.asarray((75.0,)), failed_params)

    assert not bool(actual[3])
    assert not bool(actual[4]["exogenous_valid"])
    assert jnp.allclose(actual[2], expected[2])
    assert jnp.allclose(actual[4]["flow_rate_penalty"], expected[4]["flow_rate_penalty"])
    assert jnp.allclose(actual[0], expected[0])


def test_equalization_invalid_initial_state_reports_held_state() -> None:
    """A held step after invalid initialization reports the initial observation and level."""
    env = make_equalization_environment(EqualizationTankConfig(level_noise_std=0.0))
    params = env.default_params()
    tank_params = params.model_params.nodes["tank"]
    assert isinstance(tank_params, HoldupParams)
    nodes = dict(params.model_params.nodes)
    nodes["tank"] = replace(tank_params, v_min_m3=jnp.asarray(200.0))
    invalid_params = replace(params, model_params=replace(params.model_params, nodes=nodes))
    initial_observation, state = env.reset(jax.random.key(106), invalid_params)

    observation, _, reward, done, info = env.step(
        jax.random.key(107), state, jnp.asarray((75.0,)), invalid_params
    )

    assert not bool(done)
    assert int(info["integration_status"]) == AdvanceStatus.INVALID_INITIAL_STATE
    assert reward == 0.0
    assert jnp.array_equal(observation, initial_observation)
    assert jnp.isclose(info["true_level"], env.config.tank_max_level / 2.0)


def test_equalization_reports_inlet_and_overflow_above_pump_range() -> None:
    """Rain-storm flow and capacity overflow retain the declared inlet range above pump capacity."""
    env = make_equalization_environment(
        EqualizationTankConfig(
            tank_min_level=4.99,
            tank_max_level=5.0,
            disturbance_specs=(DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.0, 10.0, 4.0),),
            level_noise_std=0.0,
            diurnal_amplitude=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    params = env.default_params()
    _, state = env.reset(jax.random.key(108), params)
    state = _state_with_rain_storm(state, magnitude=10.0, duration=5)

    observation, _, _, _, info = env.step(jax.random.key(109), state, jnp.asarray((0.0,)), params)

    assert jnp.isclose(info["inlet_flow"], 175.0)
    assert info["overflow_flow"] > 150.0
    assert info["overflow_penalty"] > 0.0
    assert bool(env.observation_space.contains(observation))


def test_equalization_continues_after_multi_interval_decision() -> None:
    """A long decision advances the tank without applying an episode reset."""
    env = make_equalization_environment(
        EqualizationTankConfig(
            decision_intervals=30,
            parameter_draw_scale=0.5,
            level_noise_std=0.0,
        )
    )
    params = env.default_params()
    key = jax.random.key(110)
    _, state = env.reset(jax.random.key(111), params)

    step = jax.jit(env.step)(key, state, jnp.asarray((75.0,)), params)

    assert not bool(step[3])
    assert int(step[1].time_index) == 30


def test_equalization_rejects_invalid_tank_and_sensor_configuration() -> None:
    """Tank level, target, sensor response, and calendar bounds reject invalid values."""
    with pytest.raises(ValueError):
        EqualizationTankConfig(tank_max_level=0.0, tank_min_level=0.0)
    with pytest.raises(ValueError):
        EqualizationTankConfig(tank_min_level=-1.0)
    with pytest.raises(ValueError):
        EqualizationTankConfig(target_level_fraction=-0.1)
    with pytest.raises(ValueError):
        EqualizationTankConfig(target_level_fraction=1.1)
    with pytest.raises(ValueError):
        EqualizationTankConfig(level_t90=-0.1)
    with pytest.raises(ValueError):
        EqualizationTankConfig(steps_per_day=0)


def test_equalization_sensor_noise_matches_configured_standard_deviation() -> None:
    """A zero-response-time level sensor emits the configured keyed noise scale."""
    env = make_equalization_environment(
        EqualizationTankConfig(
            level_t90=0.0,
            level_noise_std=0.1,
            diurnal_amplitude=0.0,
            min_flow=75.0,
            max_flow=75.0,
            mean_flow=75.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    params = env.default_params()
    key = jax.random.key(21)
    observation, state = env.reset(key, params)

    def scan_step(
        carry: EnvState[Handle, EqualizationScenarioState],
        index: jax.Array,
    ) -> tuple[EnvState[Handle, EqualizationScenarioState], jax.Array]:
        next_observation, next_state, _, _, _ = env.step(
            jax.random.fold_in(key, index), carry, jnp.asarray((75.0,)), params
        )
        return next_state, next_observation[0] * env.config.tank_max_level

    def scan_rollout(initial: EnvState[Handle, EqualizationScenarioState]):
        return jax.lax.scan(scan_step, initial, jnp.arange(512))

    _, levels = jax.jit(scan_rollout)(state)
    measured_std = jnp.std(levels)

    assert bool(jnp.isfinite(observation).all())
    assert jnp.abs(measured_std - 0.1) < 0.02


