import dataclasses
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.bsm1 import (
    BSM1_OPEN_LOOP_REACTORS,
    HANDLE_LIMITS,
    BSM1Config,
    BSM1State,
    Observation,
    OperatingPoint,
    SeasonalTemperature,
    make_bsm1_benchmark,
)
from process_control.control_slots.loop import Loop
from process_control.control_slots.sources import Fixed, Source
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION

CONSTANT_INFLUENT = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(1.0, 0.0, 0.0, 0.0))
STEPS_PER_DAY = 96
Q_W = 385.0 / 24.0
KLA_MAX = HANDLE_LIMITS["kla_5"][1]
Q_W_MAX = HANDLE_LIMITS["q_w"][1]
QUANTITIES = ("oxygen_3", "oxygen_5", "s_nox_2", "s_nh_5", "effluent_s_nh", "mlss", "underflow_tss", "blanket_height")
IDEAL = tuple(Observation(quantity, 1.0) for quantity in QUANTITIES)

type Rollout = tuple[BSM1State, tuple[jax.Array, jax.Array, dict[str, jax.Array]]]


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _rollout(
    config: BSM1Config, actions: jax.Array, steps: int = STEPS_PER_DAY, states: BSM1State | None = None
) -> Rollout:
    reset, step = make_bsm1_benchmark(config)
    if states is None:
        start, _ = reset(jax.random.key(0))

        def repeat_state(leaf: jax.Array) -> jax.Array:
            return jnp.stack([leaf] * actions.shape[0])

        states = jax.tree.map(repeat_state, start)
    keys = jax.random.split(jax.random.key(1), steps)

    def run(action: jax.Array, state: BSM1State) -> Rollout:
        def body(current: BSM1State, key: jax.Array):
            current, observation, reward, _, info = step(current, action, key)
            return current, (observation, reward, info)

        return jax.lax.scan(body, state, keys)

    return jax.jit(jax.vmap(run))(actions, states)


def _observed(observations: jax.Array, quantity: str) -> jax.Array:
    return observations[..., QUANTITIES.index(quantity)]


@pytest.fixture(scope="module")
def default_runs(float64: None) -> Rollout:
    """One day of the default problem under constant influent, for each of a set of actions."""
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
    config = BSM1Config(observations=IDEAL, influent=CONSTANT_INFLUENT)
    return _rollout(config, actions)


class TestDefaultProblem:
    def test_aeration_trades_energy_for_effluent_quality(self, default_runs: Rollout) -> None:
        """Harder aeration raises oxygen and aeration energy while lowering effluent ammonia and EQ."""
        _, (observations, _, info) = default_runs
        high, low = 1, 2

        assert jnp.mean(_observed(observations[high], "oxygen_3")) > jnp.mean(_observed(observations[low], "oxygen_3"))
        assert jnp.mean(info["aeration_energy"][high]) > jnp.mean(info["aeration_energy"][low])
        assert jnp.mean(info["effluent_s_nh"][high]) < jnp.mean(info["effluent_s_nh"][low])
        assert jnp.mean(info["effluent_quality"][high]) < jnp.mean(info["effluent_quality"][low])

    def test_reward_weighs_quality_against_cost(self, default_runs: Rollout) -> None:
        """Neither the cheapest nor the most aerated action wins: the moderate one earns more than both."""
        _, (_, rewards, _) = default_runs
        moderate, high, low = 0, 1, 2

        assert rewards.dtype == jnp.float32
        assert jnp.mean(rewards[moderate]) > jnp.mean(rewards[high])
        assert jnp.mean(rewards[moderate]) > jnp.mean(rewards[low])

    def test_maximum_aeration_keeps_oxygen_below_saturation(self, default_runs: Rollout) -> None:
        """At the kLa limit the stiff oxygen balance stays within [0, S_O,sat], the 8 g/m³ of 15 °C water."""
        _, (observations, _, _) = default_runs
        oxygen = jnp.stack([_observed(observations[4], "oxygen_3"), _observed(observations[4], "oxygen_5")])

        assert jnp.all((oxygen >= 0.0) & (oxygen <= 8.0))

    def test_actions_beyond_the_limits_are_clipped(self, default_runs: Rollout) -> None:
        """Commands above the Table 15 limits act exactly like the limits."""
        _, (observations, rewards, _) = default_runs

        assert jnp.array_equal(observations[3], observations[4])
        assert jnp.array_equal(rewards[3], rewards[4])

    def test_wastage_follows_the_qw_action(self, default_runs: Rollout) -> None:
        """After the first interval no wastage removes no sludge, while the open-loop Qw wastes Qw times the Table 8 underflow solids."""
        _, (_, _, info) = default_runs

        assert jnp.allclose(info["sludge_wastage"][5, 1:], 0.0)
        assert jnp.allclose(info["sludge_wastage"][0, 0], 6394.0 * 385.0 / 1000.0, rtol=0.01)

    def test_nitrate_controller_holds_its_setpoint(self, default_runs: Rollout) -> None:
        """Qa on the BSM1 nitrate controller brings reactor 2 nitrate to 1 g N/m³ within a day."""
        _, (observations, _, info) = default_runs

        assert jnp.allclose(jnp.mean(_observed(observations[0, -STEPS_PER_DAY // 4 :], "s_nox_2")), 1.0, atol=0.1)
        assert info["q_a"][0, -1] < 55338.0 / 24.0


def test_operating_point_holds_without_a_transient() -> None:
    """Every handle fixed at the open-loop point under constant influent keeps the plant where it started."""
    operating = OperatingPoint().values()
    drives: dict[str, Source | Loop] = {name: Fixed(value) for name, value in operating.items()}
    config = BSM1Config(drives=drives, drive_sensors={}, observations=IDEAL, influent=CONSTANT_INFLUENT)
    (end, (observations, _, info)) = _rollout(config, jnp.zeros((1, 0)))

    reactors = jnp.stack([end.plant[f"reactor_{index}"][0] for index in range(1, 6)])
    assert jnp.allclose(reactors, jnp.array(BSM1_OPEN_LOOP_REACTORS), rtol=0.01, atol=1e-3)
    assert jnp.allclose(info["effluent_tss"], 12.5, rtol=0.01)
    assert not jnp.any(info["infeasible_hydraulics"])


def test_influent_temperature_is_the_profile_temperature(default_runs: Rollout) -> None:
    """By default the reactors run at the 15 °C of the BSM1 influent files."""
    _, (_, _, info) = default_runs

    assert jnp.allclose(info["temperature"], 15.0)


def test_cold_season_slows_nitrification() -> None:
    """At the winter minimum the reactors run near 10 °C and leave more ammonia than at the summer maximum."""
    config = BSM1Config(observations=IDEAL, influent=CONSTANT_INFLUENT, temperature=SeasonalTemperature())
    reset, _ = make_bsm1_benchmark(config)
    start, _ = reset(jax.random.key(0))
    winter, summer = (dataclasses.replace(start, temperature_phase=jnp.asarray(phase)) for phase in (0.75, 0.25))
    def stack_seasons(first: jax.Array, second: jax.Array) -> jax.Array:
        return jnp.stack((first, second))

    states = jax.tree.map(stack_seasons, winter, summer)
    _, (observations, _, info) = _rollout(config, jnp.array([[10.0, 3.5, Q_W]] * 2), states=states)

    late_ammonia = jnp.mean(_observed(observations[:, -STEPS_PER_DAY // 4 :], "effluent_s_nh"), axis=1)
    assert jnp.allclose(info["temperature"][0], 10.0, atol=0.05)
    assert jnp.allclose(info["temperature"][1], 20.0, atol=0.05)
    assert late_ammonia[0] > 1.5 * late_ammonia[1]
