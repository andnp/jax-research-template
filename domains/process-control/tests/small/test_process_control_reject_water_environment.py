from collections.abc import Callable
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.reject_water.config import RejectWaterConfig
from process_control_benchmarks.reject_water.environment import RejectWaterEnvironment, _metrics, make_reject_water_environment


@cache
def _environment(config: RejectWaterConfig) -> tuple[RejectWaterEnvironment, Callable[..., Any], Callable[..., Any]]:
    environment = make_reject_water_environment(config)
    return environment, jax.jit(environment.reset), jax.jit(environment.step)


def _first_step(config: RejectWaterConfig, fraction: float):
    environment, reset, step = _environment(config)
    params = environment.default_params()
    initial_observation, state = reset(jax.random.PRNGKey(0), params)
    observation, _, reward, done, info = step(jax.random.PRNGKey(1), state, jnp.asarray((fraction,)), params)
    return initial_observation, observation, reward, done, info


@pytest.mark.parametrize(("fraction", "expected_flow"), [(0.0, 0.0), (1.0, RejectWaterConfig().q_reject_max)])
def test_action_sets_the_return_rate_between_its_endpoints(fraction: float, expected_flow: float) -> None:
    """Action 0 holds reject water and action 1 returns at full rate while the reset tank holds enough."""
    _, observation, _, done, info = _first_step(RejectWaterConfig(), fraction)

    assert float(info["reject_flow"]) == pytest.approx(expected_flow)
    assert float(info["reject_shortfall_volume"]) == 0.0
    assert observation.shape == (6,)
    assert not bool(done)


def test_observed_tank_level_is_the_post_step_volume() -> None:
    """A shut valve on the half-full reset tank shows exactly one interval of production in the observation."""
    config = RejectWaterConfig()
    initial_observation, observation, _, _, info = _first_step(config, 0.0)

    assert float(initial_observation[1]) == 0.5
    assert observation[1] == pytest.approx(info["tank_volume"] / config.reject_tank_max)
    assert observation[1] == pytest.approx(0.5 + config.reject_production * config.dt_h / config.reject_tank_max, rel=1e-5)


def test_reject_water_step_continues_across_decisions() -> None:
    """Keep the same tank and advance its scenario clock after every decision."""
    config = RejectWaterConfig()
    environment, reset, step = _environment(config)
    params = environment.default_params()
    _, state = reset(jax.random.PRNGKey(0), params)
    action = jnp.asarray((0.3,))

    _, first_state, _, first_done, _ = step(jax.random.PRNGKey(1), state, action, params)
    _, second_state, _, second_done, _ = step(jax.random.PRNGKey(2), first_state, action, params)

    assert not bool(first_done) and not bool(second_done)
    assert second_state.scenario_state.step_count == 2 * config.decision_intervals


def test_overflow_is_priced_as_lost_production() -> None:
    """A shut valve on a full tank spills production; the reward charges the spill as a fraction of production."""
    config = RejectWaterConfig(reject_tank_max=1.0, reject_tank_initial_fraction=1.0)
    _, _, reward, _, info = _first_step(config, 0.0)

    assert float(info["overflow_flow"]) == pytest.approx(config.reject_production, rel=1e-4)
    assert float(reward) == pytest.approx(-config.reward_w_overflow * info["overflow_flow"] / config.reject_production)


def test_reward_scores_ideal_ammonia_not_the_noisy_analyzer() -> None:
    """A noise-dominated analyzer changes the observation but not the reward, which reads the ideal sensor."""
    quiet = RejectWaterConfig(nh4_baseline=10.0, nh4_noise_std=0.0, nh4_sample_interval_h=0.0)
    noisy = RejectWaterConfig(nh4_baseline=10.0, nh4_noise_std=20.0, nh4_sample_interval_h=0.0)
    _, quiet_observation, quiet_reward, _, _ = _first_step(quiet, 0.0)
    _, noisy_observation, noisy_reward, _, _ = _first_step(noisy, 0.0)

    assert float(quiet_reward) < 0.0
    assert float(noisy_reward) == pytest.approx(float(quiet_reward))
    assert float(noisy_observation[0]) != pytest.approx(float(quiet_observation[0]))


def test_shortfall_uses_the_lost_production_volume_rate() -> None:
    """A cubic meter of unmet return uses the overflow's existing lost-production price."""
    config = RejectWaterConfig()
    constants = _environment(config)[0].default_params().constants
    sensors = {
        "nh4_ideal": jnp.asarray(0.0),
        "nh4": jnp.asarray(0.0),
        "tank_volume": jnp.asarray(1.0),
        "main_flow": jnp.asarray(1.0),
        "reject_flow": jnp.asarray(0.0),
        "reject_shortfall_volume": jnp.asarray(2.0),
        "overflow_flow": jnp.asarray(0.0),
    }

    metrics = _metrics(sensors, constants, jnp.asarray(config.reject_production), jnp.dtype(jnp.float32))

    assert float(metrics.reject_shortfall_cost) == pytest.approx(
        config.reward_w_overflow * 2.0 / (config.reject_production * config.dt_h)
    )
    assert float(metrics.overflow_cost) == 0.0
