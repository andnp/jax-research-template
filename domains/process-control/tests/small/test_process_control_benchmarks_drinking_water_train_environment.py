from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest
from process_control.model import Handle, Params
from process_control_benchmarks.drinking_water_train.config import DrinkingWaterTrainConfig
from process_control_benchmarks.drinking_water_train.environment import (
    DrinkingWaterEnvironmentScenario,
    DrinkingWaterTrainEnvironment,
    make_drinking_water_environment,
)
from process_control_benchmarks.drinking_water_train.scenario import DrinkingWaterScenarioParams
from process_control_benchmarks.environment import EnvParams, EnvState

Reset = Callable[
    [jax.Array, EnvParams[Params, DrinkingWaterScenarioParams]],
    tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario]],
]
Step = Callable[
    [jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario], jax.Array, EnvParams[Params, DrinkingWaterScenarioParams]],
    tuple[jax.Array, EnvState[Handle, DrinkingWaterEnvironmentScenario], jax.Array, jax.Array, dict[str, jax.Array]],
]


class DrinkingTrainFixture(NamedTuple):
    config: DrinkingWaterTrainConfig
    environment: DrinkingWaterTrainEnvironment
    params: EnvParams[Params, DrinkingWaterScenarioParams]
    reset: Reset
    step: Step


@pytest.fixture(scope="module")
def drinking_train() -> DrinkingTrainFixture:
    config = DrinkingWaterTrainConfig()
    environment = make_drinking_water_environment(config)
    return DrinkingTrainFixture(
        config,
        environment,
        environment.default_params(),
        jax.jit(environment.reset),
        jax.jit(environment.step),
    )


def test_reset_step_and_interval_quantity_accounting(drinking_train: DrinkingTrainFixture) -> None:
    """One decision reports interval costs from held inputs and cumulative membrane deltas."""
    config, _, params, reset, step = drinking_train
    key = jax.random.PRNGKey(2)
    observation, state = reset(key, params)

    next_observation, _, reward, done, info = step(
        jax.random.PRNGKey(3), state, jnp.asarray([0.3, 0.0, 0.5]), params
    )

    assert observation.shape == (8,)
    assert jnp.allclose(observation[4], 0.2)
    assert next_observation.shape == (8,)
    assert info["terminal_observation"].shape == (8,)
    assert jnp.all((next_observation >= 0.0) & (next_observation <= 1.0))
    assert jnp.isfinite(reward)
    assert not done
    assert info["delivered_volume_m3"] > 0.0
    assert jnp.allclose(
        info["coagulant_mass_kg"],
        info["coagulant_dose"] * info["inflow"] * config.dt_h / 1000.0,
    )
    assert jnp.allclose(
        info["chlorine_mass_kg"],
        info["chlorine_dose"] * info["delivered_volume_m3"] / 1000.0,
    )


def test_backwash_reduces_delivered_volume_and_rearms_after_low_command(
    drinking_train: DrinkingTrainFixture,
) -> None:
    """Backwash reduces product for its active time and a later low command rearms it."""
    config, _, params, reset, step = drinking_train
    _, state = reset(jax.random.PRNGKey(4), params)

    _, washed, _, _, wash_info = step(
        jax.random.PRNGKey(5), state, jnp.asarray([0.3, 1.0, 0.5]), params
    )
    _, idle_state, _, _, idle_info = step(
        jax.random.PRNGKey(6), washed, jnp.asarray([0.3, 0.0, 0.5]), params
    )
    _, _, _, _, second_wash_info = step(
        jax.random.PRNGKey(7), idle_state, jnp.asarray([0.3, 1.0, 0.5]), params
    )

    assert wash_info["delivered_volume_m3"] < idle_info["delivered_volume_m3"]
    assert wash_info["hours_since_backwash"] <= config.dt_h
    assert idle_info["hours_since_backwash"] > wash_info["hours_since_backwash"]
    assert second_wash_info["delivered_volume_m3"] < idle_info["delivered_volume_m3"]


def test_higher_coagulant_dose_reduces_doc(drinking_train: DrinkingTrainFixture) -> None:
    """More coagulant removes dissolved organic carbon in the bound train."""
    _, _, params, reset, step = drinking_train
    _, state = reset(jax.random.PRNGKey(7), params)

    _, _, _, _, low = step(
        jax.random.PRNGKey(8), state, jnp.asarray([0.1, 0.0, 0.5]), params
    )
    _, _, _, _, high = step(
        jax.random.PRNGKey(8), state, jnp.asarray([0.8, 0.0, 0.5]), params
    )

    assert high["post_coag_doc"] < low["post_coag_doc"]
