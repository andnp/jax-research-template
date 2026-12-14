from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.reject_water.config import RejectWaterConfig
from process_control_benchmarks.reject_water.environment import RejectWaterScenarioState, make_reject_water_environment

type RejectWaterState = EnvState[Handle, RejectWaterScenarioState]
type Policy = Callable[[jax.Array], jax.Array]


def _rollout(config: RejectWaterConfig, policy: Policy, steps: int, seeds: int):
    """Run `seeds` episodes of one policy in a single compiled, vmapped scan."""
    environment = make_reject_water_environment(config)
    params = environment.default_params()

    def episode(seed: jax.Array):
        observation, state = environment.reset(jax.random.fold_in(jax.random.PRNGKey(0), seed), params)

        def advance(carry: tuple[RejectWaterState, jax.Array], index: jax.Array):
            current, current_observation = carry
            step_key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(1), seed), index)
            next_observation, next_state, reward, _, info = environment.step(step_key, current, policy(current_observation), params)
            return (next_state, next_observation), (reward, info["overflow_flow"])

        _, (reward, overflow) = jax.lax.scan(advance, (state, observation), jnp.arange(steps))
        return reward, overflow

    return jax.jit(jax.vmap(episode))(jnp.arange(seeds))


def constant_policy(fraction: float) -> Policy:
    def policy(observation: jax.Array) -> jax.Array:
        del observation
        return jnp.asarray((fraction,))

    return policy


def headroom_policy(config: RejectWaterConfig, cap: float) -> Policy:
    """Return what the nitrifying zone can absorb after main-flow load, reading only the observation."""
    pass_through = config.reject_production / config.q_reject_max

    def policy(observation: jax.Array) -> jax.Array:
        level = observation[1]
        main_flow = config.min_flow + observation[3] * (config.max_flow - config.min_flow)
        main_load = main_flow * config.influent_nh4 / config.plant_volume
        fraction = (cap - main_load) * config.plant_volume / (config.reject_nh4 * config.q_reject_max)
        fraction = jnp.where(level > 0.85, jnp.maximum(fraction, pass_through), fraction)
        return jnp.clip(fraction, 0.0, 1.0)[None]

    return policy


def daily_return(config: RejectWaterConfig, policy: Policy, warm_steps: int, days: int, seeds: int = 4) -> tuple[float, float]:
    """Mean reward and overflow per day over seeds, scoring only after the warm-up."""
    reward, overflow = _rollout(config, policy, warm_steps + config.steps_per_day * days, seeds)
    scale = days * seeds
    return float(jnp.sum(reward[:, warm_steps:])) / scale, float(jnp.sum(overflow[:, warm_steps:])) / scale


def assert_policy_ranking(config: RejectWaterConfig, warm_steps: int, days: int) -> None:
    """Shut loses most, pass-through beats full-open, and the headroom rule beats pass-through with no overflow."""
    pass_through_fraction = config.reject_production / config.q_reject_max
    shut, _ = daily_return(config, constant_policy(0.0), warm_steps, days)
    pass_through, _ = daily_return(config, constant_policy(pass_through_fraction), warm_steps, days)
    full_open, _ = daily_return(config, constant_policy(1.0), warm_steps, days)
    headroom, headroom_overflow = daily_return(config, headroom_policy(config, cap=8.0), warm_steps, days)

    assert shut < pass_through
    assert full_open < pass_through
    assert pass_through < headroom
    assert headroom_overflow == 0.0


@pytest.mark.parametrize("days", [3, 7], ids=["three_days", "seven_days"])
@pytest.mark.parametrize("warm_steps", [0, 300], ids=["reset", "quarter_day_warm_start"])
def test_policy_ranking_rewards_timing_the_return(warm_steps: int, days: int) -> None:
    """A load-aware return beats every constant rate whatever the start phase or horizon, so stored inventory cannot decide it."""
    assert_policy_ranking(RejectWaterConfig(), warm_steps, days)


@pytest.mark.parametrize("nitrification_rate", [7.5, 8.5, 9.5, 10.0], ids=lambda rate: f"rate_{rate}")
def test_policy_ranking_holds_across_the_calibrated_nitrification_band(nitrification_rate: float) -> None:
    """The ranking holds across the band of assumed nitrification rates documented on the config."""
    assert_policy_ranking(RejectWaterConfig(nitrification_rate=nitrification_rate), warm_steps=0, days=3)
