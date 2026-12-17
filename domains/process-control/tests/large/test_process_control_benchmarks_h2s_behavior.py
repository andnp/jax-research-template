"""Long qualitative contracts for the identified bound scrubber environment."""

from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.environment import (
    H2SEnvironmentScenario,
    H2SScrubberEnvironment,
    make_h2s_scrubber_environment,
)
from process_control_benchmarks.h2s_scrubber.scenario import initial_exogenous


def _compiled_rollout(
    environment: H2SScrubberEnvironment, steps: int
) -> Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    params = environment.default_params()

    @jax.jit
    def rollout(key: jax.Array, action: jax.Array) -> tuple[jax.Array, jax.Array]:
        observation, state = environment.reset(key, params)

        def body(
            carry: tuple[EnvState[Handle, H2SEnvironmentScenario], jax.Array], index: jax.Array
        ) -> tuple[
            tuple[EnvState[Handle, H2SEnvironmentScenario], jax.Array],
            tuple[jax.Array, jax.Array],
        ]:
            current, rng = carry
            rng, step_key = jax.random.split(rng)
            observation, current, reward, _, _ = environment.step(step_key, current, action, params)
            return (current, rng), (observation, reward)

        (_, _), (observations, rewards) = jax.lax.scan(body, (state, key), jnp.arange(steps))
        return jnp.concatenate((observation[None, :], observations), axis=0), rewards

    return rollout


def test_bound_environment_resets_and_advances_with_finite_public_outputs() -> None:
    """Reset exposes normalized observations.

    One public environment step advances the episode and returns finite reward and status.
    """
    config = replace(H2SScrubberConfig(), supervisory_period_hours=H2SScrubberConfig.dt, steps_per_day=1_000)
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params()
    observation, state = environment.reset(jax.random.key(71), params)
    next_observation, next_state, reward, done, info = environment.step(
        jax.random.key(72), state, jnp.full((3,), 0.5), params
    )

    assert observation.shape == next_observation.shape == (12,)
    assert jnp.all(jnp.isfinite(observation)) and jnp.all(jnp.isfinite(next_observation))
    assert jnp.isclose(observation[2], config.sump.nominal_level_m / config.sump.level_max_m)
    assert observation[3] > 0.0 and observation[5] > 0.0
    assert 0.0 <= observation[6] <= 1.0
    expected_time_fraction = next_state.time_index / config.steps_per_day
    assert jnp.isclose(next_observation[11], expected_time_fraction)
    assert int(state.episode_step) == 0
    assert int(next_state.episode_step) == 1
    assert reward.shape == () and jnp.isfinite(reward)
    assert not bool(done)
    assert "integration_status" in info


def test_high_reagent_setpoints_improve_removal_after_a_day() -> None:
    """High reagent controls improve removal.

    Both rollouts use the same synthetic scenario and differ only in the agent action.
    """
    config = replace(H2SScrubberConfig(), supervisory_period_hours=H2SScrubberConfig.dt, steps_per_day=300)
    environment = make_h2s_scrubber_environment(config)
    rollout = _compiled_rollout(environment, config.steps_per_day)
    low, _ = rollout(jax.random.key(81), jnp.zeros((3,)))
    high, _ = rollout(jax.random.key(81), jnp.array((1.0, 1.0, 0.0)))

    assert jnp.mean(high[-12:, 6]) > jnp.mean(low[-12:, 6])


def test_high_dosing_costs_more_than_low_dosing() -> None:
    """Higher dosing incurs more cost.

    The comparison uses the environment reward for matched seeded intervals.
    """
    config = replace(H2SScrubberConfig(), supervisory_period_hours=H2SScrubberConfig.dt, steps_per_day=300)
    environment = make_h2s_scrubber_environment(config)
    rollout = _compiled_rollout(environment, 24)
    _, low_rewards = rollout(jax.random.key(91), jnp.zeros((3,)))
    _, high_rewards = rollout(jax.random.key(91), jnp.array((1.0, 1.0, 0.0)))

    assert jnp.mean(high_rewards) < jnp.mean(low_rewards)


def test_pi_loops_move_ph_and_orp_toward_their_setpoints() -> None:
    """The remote pH and ORP loops make directional progress over a long rollout.

    Compare the final moving mean with each configured supervisory target.
    """
    config = replace(H2SScrubberConfig(), supervisory_period_hours=H2SScrubberConfig.dt, steps_per_day=1_000)
    environment = make_h2s_scrubber_environment(config)
    rollout = _compiled_rollout(environment, 1_000)
    action = jnp.array(
        (
            (config.caustic.setpoint.default - config.caustic.setpoint.low)
            / (config.caustic.setpoint.high - config.caustic.setpoint.low),
            (config.bleach.setpoint.default - config.bleach.setpoint.low)
            / (config.bleach.setpoint.high - config.bleach.setpoint.low),
            (config.makeup.setpoint.default - config.makeup.setpoint.low)
            / (config.makeup.setpoint.high - config.makeup.setpoint.low),
        )
    )
    observations, _ = rollout(jax.random.key(101), action)
    ph = observations[-200:, 0] * 14.0
    orp = -1_000.0 + observations[-200:, 1] * 2_000.0

    assert jnp.abs(jnp.mean(ph) - config.caustic.setpoint.default) < 0.3
    assert jnp.abs(jnp.mean(orp) - config.bleach.setpoint.default) < 100.0


def test_caustic_stock_strength_changes_the_bound_liquor_ph() -> None:
    """Use configured stock strength in the caustic feed.

    Otherwise identical bound steps with weak and strong stock must change
    the resulting liquor pH.
    """
    readings = []
    for strength in (0.05, 0.5):
        config = replace(
            H2SScrubberConfig(),
            caustic=replace(H2SScrubberConfig.caustic, max_ramp=2_000.0),
            liquid=replace(H2SScrubberConfig.liquid, caustic_mass_fraction=strength),
            supervisory_period_hours=H2SScrubberConfig.dt,
            steps_per_day=1_000,
        )
        environment = make_h2s_scrubber_environment(config)
        params = environment.default_params().model_params
        key = jax.random.key(111)
        handle, _, _ = environment.model.init(key, params, initial_exogenous(config))
        _, sensors, _ = environment.model.step(
            handle,
            {
                "ph_setpoint": jnp.asarray(config.caustic.setpoint.high),
                "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
                "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
            },
            initial_exogenous(config),
            key,
            params,
        )
        readings.append(sensors["true_ph"])

    assert not jnp.isclose(readings[0], readings[1])


def test_gas_temperature_input_changes_liquor_temperature() -> None:
    """Use the declared gas temperature as a heat-transfer input.

    A warmer inlet must heat the same initialized sump more than a colder inlet.
    """
    config = replace(
        H2SScrubberConfig(),
        supervisory_period_hours=H2SScrubberConfig.dt,
        steps_per_day=1_000,
    )
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params().model_params
    key = jax.random.key(121)
    base_exogenous = initial_exogenous(config)
    handle, _, _ = environment.model.init(key, params, base_exogenous)
    action = {
        "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
        "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
        "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
    }
    temperatures = []
    for gas_temperature in (5.0, 35.0):
        _, sensors, _ = environment.model.step(
            handle,
            action,
            base_exogenous | {"gas_temperature": jnp.asarray(gas_temperature)},
            key,
            params,
        )
        temperatures.append(sensors["sump_temperature"])

    assert temperatures[1] > temperatures[0]
