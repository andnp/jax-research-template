"""Long bound BSM1 rollouts for the default control problem."""

import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control_benchmarks.bsm1.config import BSM1Config, Drive, Fixed, SeasonalTemperature
from process_control_benchmarks.bsm1.environment import BSM1ScenarioState, EnvState, Handle, make_bsm1_environment

STEPS_PER_DAY = 96
Q_W = 385.0 / 24.0
KLA_MAX = 15.0
Q_W_MAX = 1844.6 / 24.0
OBSERVATIONS = ("oxygen_3", "oxygen_5", "s_nox_2", "s_nh_5", "effluent_s_nh", "mlss", "underflow_tss", "blanket_height")
OBSERVATION_INDEX = {name: index for index, name in enumerate((
    "oxygen_3", "oxygen_4", "oxygen_5", "s_nox_2", "s_nox_5", "s_nh_5", "effluent_s_nh", "effluent_tss",
    "influent_flow", "influent_s_nh", "mlss", "underflow_tss", "blanket_height", "temperature", "kla_3", "kla_5", "q_a", "q_w"
))}
CONSTANT_INFLUENT = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0))
type Rollout = tuple[EnvState[Handle, BSM1ScenarioState], tuple[jax.Array, jax.Array, dict[str, jax.Array]]]


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _rollout(
    config: BSM1Config,
    actions: jax.Array,
    steps: int = STEPS_PER_DAY,
    states: EnvState[Handle, BSM1ScenarioState] | None = None,
) -> tuple[EnvState[Handle, BSM1ScenarioState], tuple[jax.Array, jax.Array, dict[str, jax.Array]]]:
    environment = make_bsm1_environment(config)
    params = environment.default_params()
    if states is None:
        _, start = environment.reset(jax.random.key(0), params)

        def repeat(leaf: jax.Array) -> jax.Array:
            return jnp.stack([leaf] * actions.shape[0])

        states = jax.tree.map(repeat, start)
    keys = jax.random.split(jax.random.key(1), steps)

    def run(action: jax.Array, state: EnvState[Handle, BSM1ScenarioState]):
        def body(current: EnvState[Handle, BSM1ScenarioState], key: jax.Array):
            observation, next_state, reward, _, info = environment.step(key, current, action, params)
            return next_state, (observation, reward, info)

        return jax.lax.scan(body, state, keys)

    return jax.jit(jax.vmap(run))(actions, states)


def _observed(observations: jax.Array, quantity: str) -> jax.Array:
    return observations[..., OBSERVATION_INDEX[quantity]]


@pytest.fixture(scope="module")
def default_runs(float64: None) -> Rollout:
    """One day of default bound BSM1 control under constant influent for representative actions."""
    actions = jnp.array(
        [
            [10.0, 3.5, Q_W],
            [KLA_MAX, KLA_MAX, Q_W],
            [2.0, 2.0, Q_W],
            [2.0 * KLA_MAX, 2.0 * KLA_MAX, 2.0 * Q_W_MAX],
            [KLA_MAX, KLA_MAX, Q_W_MAX],
            [10.0, 3.5, 0.0],
        ]
    )
    config = dataclasses.replace(BSM1Config(), influent=CONSTANT_INFLUENT, sensor_noise=False)
    return _rollout(config, actions)


class TestDefaultProblem:
    def test_aeration_trades_energy_for_effluent_quality(self, default_runs: Rollout) -> None:
        """Harder aeration raises oxygen and energy while lowering effluent ammonia and EQI."""
        _, (observations, _, info) = default_runs
        high, low = 1, 2

        assert jnp.mean(_observed(observations[high], "oxygen_3")) > jnp.mean(_observed(observations[low], "oxygen_3"))
        assert jnp.mean(info["aeration_energy"][high]) > jnp.mean(info["aeration_energy"][low])
        assert jnp.mean(info["effluent_s_nh"][high]) < jnp.mean(info["effluent_s_nh"][low])
        assert jnp.mean(info["effluent_quality"][high]) < jnp.mean(info["effluent_quality"][low])

    def test_reward_weighs_quality_against_cost(self, default_runs: Rollout) -> None:
        """The moderate aeration action earns more than either no-aeration or maximum aeration."""
        _, (_, rewards, _) = default_runs

        assert rewards.dtype == jnp.float32
        assert jnp.mean(rewards[0]) > jnp.mean(rewards[1])
        assert jnp.mean(rewards[0]) > jnp.mean(rewards[2])

    def test_maximum_aeration_keeps_oxygen_below_saturation(self, default_runs: Rollout) -> None:
        """At maximum kLa the stiff oxygen balance stays between zero and saturation."""
        _, (observations, _, _) = default_runs
        oxygen = jnp.stack([_observed(observations[4], "oxygen_3"), _observed(observations[4], "oxygen_5")]) * 10.0

        assert jnp.all((oxygen >= 0.0) & (oxygen <= 8.0))

    def test_actions_beyond_the_limits_are_clipped(self, default_runs: Rollout) -> None:
        """Commands above the Table 15 limits act exactly like the limits."""
        _, (observations, rewards, _) = default_runs

        assert jnp.array_equal(observations[3], observations[4])
        assert jnp.array_equal(rewards[3], rewards[4])

    def test_wastage_follows_the_qw_action(self, default_runs: Rollout) -> None:
        """Zero waste action stops waste solids accumulation after its held command reaches the plant."""
        _, (_, _, info) = default_runs

        assert jnp.allclose(info["sludge_wastage"][5, 1:], 0.0)
        assert jnp.allclose(info["sludge_wastage"][0, 0], 6394.0 * 385.0 / 1000.0, rtol=0.01)

    def test_nitrate_controller_holds_its_setpoint(self, default_runs: Rollout) -> None:
        """The default internal recycle controller brings reactor 2 nitrate to 1 g N/m³."""
        _, (observations, _, info) = default_runs

        assert jnp.allclose(jnp.mean(_observed(observations[0, -STEPS_PER_DAY // 4 :], "s_nox_2")) * 20.0, 1.0, atol=0.1)
        assert info["q_a"][0, -1] < 55338.0 / 24.0


def test_operating_point_holds_without_a_transient() -> None:
    """Fixed handles under constant influent keep the published open-loop state."""
    values = (0.0, 0.0, 10.0, 10.0, 3.5, 55338.0 / 24.0, 18446.0 / 24.0, Q_W)
    drives: dict[str, Drive] = dict(
        zip(("kla_1", "kla_2", "kla_3", "kla_4", "kla_5", "q_a", "q_r", "q_w"), map(Fixed, values), strict=True)
    )
    config = BSM1Config(drives=drives, influent=CONSTANT_INFLUENT, sensor_noise=False)
    final, (_, _, info) = _rollout(config, jnp.zeros((1, 0)))
    scenario = final.scenario_state
    assert isinstance(scenario, BSM1ScenarioState)
    reactors = jnp.stack([scenario.last_sensors[f"reactor_{index}_state"] for index in range(1, 6)])

    assert jnp.allclose(info["effluent_tss"], 12.5, rtol=0.01)
    assert jnp.all(jnp.isfinite(reactors))


def test_influent_temperature_is_the_profile_temperature(default_runs: Rollout) -> None:
    """By default the reactors run at the 15 °C of the BSM1 influent files."""
    _, (_, _, info) = default_runs

    assert jnp.allclose(info["temperature"], 15.0)


def test_cold_season_slows_nitrification() -> None:
    """At the winter minimum the reactors are colder and leave more ammonia than at the summer maximum."""
    config = dataclasses.replace(BSM1Config(), influent=CONSTANT_INFLUENT, sensor_noise=False, temperature=SeasonalTemperature())
    environment = make_bsm1_environment(config)
    params = environment.default_params()
    _, start = environment.reset(jax.random.key(0), params)
    winter = dataclasses.replace(start, scenario_state=dataclasses.replace(start.scenario_state, temperature_phase=jnp.asarray(0.75)))
    summer = dataclasses.replace(start, scenario_state=dataclasses.replace(start.scenario_state, temperature_phase=jnp.asarray(0.25)))
    def stack(first: jax.Array, second: jax.Array) -> jax.Array:
        return jnp.stack((first, second))

    states = jax.tree.map(stack, winter, summer)
    actions = jnp.asarray([[10.0, 3.5, Q_W], [10.0, 3.5, Q_W]])
    _, (observations, _, info) = _rollout(config, actions, states=states)

    late_ammonia = jnp.mean(_observed(observations[:, -STEPS_PER_DAY // 4 :], "effluent_s_nh"), axis=1) * 20.0
    assert jnp.allclose(info["temperature"][0], 10.0, atol=0.05)
    assert jnp.allclose(info["temperature"][1], 20.0, atol=0.05)
    assert late_ammonia[0] > 1.5 * late_ammonia[1]
