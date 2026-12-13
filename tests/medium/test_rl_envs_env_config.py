"""Environment configs build the environment they name and compare by value."""

import jax
import jax.numpy as jnp
import pytest
from rl_envs.env_config import GymnaxConfig, ProcessControlConfig


def test_gymnax_config_builds_an_environment_and_its_params() -> None:
    env, env_params = GymnaxConfig("CartPole-v1").build()

    assert env.spec(env_params).num_actions == 2


def test_normalized_gymnax_config_scales_continuous_actions_to_unit_bounds() -> None:
    env, env_params = GymnaxConfig("Pendulum-v1", normalized=True).build()
    spec = env.spec(env_params)

    assert spec.action_low is not None
    assert spec.action_high is not None
    assert float(spec.action_low[0]) == pytest.approx(-1.0)
    assert float(spec.action_high[0]) == pytest.approx(1.0)


def test_gymnax_configs_compare_and_hash_by_value() -> None:
    assert GymnaxConfig("CartPole-v1") == GymnaxConfig("CartPole-v1")
    assert hash(GymnaxConfig("CartPole-v1")) == hash(GymnaxConfig("CartPole-v1"))
    assert GymnaxConfig("Pendulum-v1") != GymnaxConfig("Pendulum-v1", normalized=True)


def test_gymnax_config_moves_the_episode_cutoff() -> None:
    """An episode longer than MountainCar's default 200 steps truncates exactly at the new cutoff.

    The idle action never reaches the goal, so the only way the episode can end is the cutoff.
    """
    env, env_params = GymnaxConfig("MountainCar-v0", max_steps_in_episode=300).build()
    start = env.reset(jax.random.key(0), env_params)

    def advance(state: object, key: jax.Array):
        stepped = env.step(key, state, jnp.asarray(1), env_params)
        return stepped.state, (stepped.terminated, stepped.truncated)

    _, (terminated, truncated) = jax.lax.scan(advance, start.state, jax.random.split(jax.random.key(1), 300))

    assert not bool(terminated.any())
    assert not bool(truncated[:-1].any())
    assert bool(truncated[-1])


def test_process_control_config_builds_an_environment_without_params() -> None:
    env, env_params = ProcessControlConfig("chlorine").build()

    assert env_params is None
    assert env.spec().id == "process_control:chlorine"


def test_process_control_scenario_reaches_the_environment_id() -> None:
    nominal, _ = ProcessControlConfig("h2s_scrubber", scenario="nominal").build()
    shifted, _ = ProcessControlConfig("h2s_scrubber", scenario="load_shift").build()

    assert nominal.spec().id.endswith(":nominal")
    assert shifted.spec().id.endswith(":load_shift")


def test_migrated_scenario_label_does_not_become_a_config_override() -> None:
    """A migrated benchmark keeps the bridge scenario label separate from its config fields.

    Equalization does not define a scenario config field; the label remains environment metadata.
    """
    environment, _ = ProcessControlConfig("equalization_tank", scenario="nominal").build()

    assert environment.spec().id == "process_control:equalization_tank:nominal"
