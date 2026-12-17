from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import date
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.feeds.air_temperature import AIR_TEMPERATURE_SITES, air_temperature_record
from process_control.model import Handle, Params
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.scenarios.temperature import wastewater_temperature
from process_control_benchmarks.bsm1.config import Open, RecordedTemperature
from process_control_benchmarks.bsm1.model import HANDLE_LIMITS, OPEN_LOOP_LAYER_TSS
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import (
    AvNScenarioState,
    BSM1AvNEnvironment,
    _temperature,
    make_bsm1_avn_environment,
)
from process_control_benchmarks.bsm1_avn.initial_state import (
    BSM1AvNInitialState,
    avn_layout_with_carbon,
    seeded_reactors,
)
from process_control_benchmarks.environment import EnvParams, EnvState


@pytest.fixture(scope="module")
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def seeded_initial_state(float64: None) -> BSM1AvNInitialState:
    """Build one shared seed without the 30-day default pre-run."""
    del float64
    layout = avn_layout_with_carbon()
    reactors = jnp.asarray(seeded_reactors(), dtype=jnp.float64)
    layer_tss = jnp.asarray(OPEN_LOOP_LAYER_TSS, dtype=jnp.float64)
    settler = settled_state(layout, reactors, layer_tss)["settler"]
    return BSM1AvNInitialState(
        np.asarray(reactors),
        np.asarray(layer_tss),
        np.asarray(settler),
        np.asarray(0.0),
    )


class BoundRun(NamedTuple):
    environment: BSM1AvNEnvironment
    params: EnvParams[Params, None]
    observation: jax.Array
    state: EnvState[Handle, AvNScenarioState]
    step: Callable[
        [jax.Array, EnvState[Handle, AvNScenarioState], jax.Array],
        tuple[jax.Array, EnvState[Handle, AvNScenarioState], jax.Array, jax.Array, dict[str, jax.Array]],
    ]


@pytest.fixture(scope="module")
def bound_run(seeded_initial_state: BSM1AvNInitialState) -> BoundRun:
    """Share one seeded environment and compiled hourly step across contracts."""
    influent = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=seeded_initial_state, influent=influent, sensor_noise=False)
    )
    params = environment.default_params()
    observation, state = environment.reset(jax.random.key(0), params)

    def step(key: jax.Array, current: EnvState[Handle, AvNScenarioState], action: jax.Array):
        return environment.step(key, current, action, params)

    return BoundRun(environment, params, observation, state, jax.jit(step))


def test_jitted_hourly_decision_runs_with_asmg1_state(bound_run: BoundRun) -> None:
    """One compiled AvN decision keeps ASMG1 state finite and returns scored integrals.

    Noise is disabled and the seeded state avoids the 30-day initialization run.
    """
    _, _, observation, state, compiled_step = bound_run
    action = jnp.asarray((2.0, 1.0, 0.0), dtype=jnp.float32)
    next_observation, next_state, reward, done, info = compiled_step(jax.random.key(1), state, action)

    assert not bool(done)
    assert next_observation.shape == observation.shape == (15,)
    assert next_state.scenario_state.step_count == 1
    assert jnp.isfinite(reward)
    assert jnp.all(jnp.isfinite(next_observation))
    assert jnp.isfinite(info["energy_eur"])
    assert jnp.isfinite(info["n2o_n_kg"])


def test_failed_interval_holds_state_and_keeps_task_open(bound_run: BoundRun) -> None:
    """A nonfinite action reports failure without resetting the last accepted AvN state."""
    _, _, _, state, compiled_step = bound_run
    action = jnp.asarray((jnp.nan, 1.0, 0.0), dtype=jnp.float32)

    _, next_state, _, done, info = compiled_step(jax.random.key(21), state, action)

    assert not bool(done)
    assert bool(info["held_last_good"])
    assert next_state.scenario_state.time_h == state.scenario_state.time_h
    assert all(
        bool(jnp.array_equal(next_leaf, state_leaf))
        for next_leaf, state_leaf in zip(
            jax.tree.leaves(next_state.handle), jax.tree.leaves(state.handle), strict=True
        )
    )


def test_bound_avn_has_three_actions_and_complete_observations(bound_run: BoundRun) -> None:
    """
    A bound AvN hour exposes all three actions and fifteen observation channels.
    """
    environment, _, observation, state, compiled_step = bound_run
    action = jnp.asarray((2.0, 1.0, 0.0), dtype=jnp.float32)
    next_observation, _, reward, done, info = compiled_step(jax.random.key(2), state, action)

    assert environment.action_space.shape == (3,)
    assert observation.shape == next_observation.shape == environment.observation_space.shape == (15,)
    assert jnp.allclose(observation[9:11], jnp.asarray((0.0, 1.0)))
    assert jnp.isfinite(reward) and not bool(done)
    assert {"energy_eur", "n2o_eur", "permit_levy_increment_eur"} <= set(info)


def test_reward_scale_keeps_a_nonviolating_hour_near_unit_cost(bound_run: BoundRun) -> None:
    """
    A nonviolating seeded dry hour has order-one negative reward.
    """
    _, _, _, state, compiled_step = bound_run
    _, _, reward, done, info = compiled_step(
        jax.random.key(3), state, jnp.asarray((2.0, 1.0, 0.0), dtype=jnp.float32)
    )

    assert not bool(done)
    assert info["permit_levy_increment_eur"] == 0.0
    assert -3.0 <= reward <= -0.3


def test_bound_environment_assesses_one_two_hour_composite_after_three_hours(bound_run: BoundRun) -> None:
    """
    The real hourly environment closes and assesses one two-hour composite by hour three.
    """
    _, _, _, state, compiled_step = bound_run
    action = jnp.asarray((1.5, 0.65, 0.0), dtype=jnp.float32)
    for hour in range(3):
        _, state, _, done, _ = compiled_step(jax.random.fold_in(jax.random.key(4), hour), state, action)
        assert not bool(done)

    assert state.scenario_state.compliance.composite_count == 1
    assert state.scenario_state.compliance.assessed_composite_count == 1


def test_recorded_temperature_day_sets_bound_levy_calendar_year(
    seeded_initial_state: BSM1AvNInitialState, float64: None
) -> None:
    """
    A recorded day crossing New Year advances the bound levy year at midnight.
    """
    del float64
    temperature = RecordedTemperature(jnp.full((48,), 15.0), start_day=0, record_start_date=date(2021, 12, 31))
    environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=seeded_initial_state, temperature=temperature, sensor_noise=False)
    )
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(5), params)
    state = replace(state, scenario_state=replace(state.scenario_state, time_h=jnp.asarray(23.0)))
    action = jnp.asarray((1.5, 0.65, 0.0), dtype=jnp.float32)

    def step(key: jax.Array, current: EnvState[Handle, AvNScenarioState]):
        return environment.step(key, current, action, params)

    compiled_step = jax.jit(step)
    _, next_state, _, done, _ = compiled_step(jax.random.key(6), state)

    assert not bool(done)
    assert jnp.isclose(next_state.scenario_state.time_h, 24.0)
    assert next_state.scenario_state.compliance.levy_assessment_year == 2022


def test_open_wastage_is_a_policy_action_and_observation(
    seeded_initial_state: BSM1AvNInitialState, float64: None
) -> None:
    """
    Open q_w adds its bounded flow to policy actions and observations.
    """
    del float64
    environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=seeded_initial_state, wastage=Open("q_w", 2.0, 10.0), sensor_noise=False)
    )
    observation, _ = environment.reset(jax.random.key(7), environment.default_params())

    assert environment.action_space.shape == (4,)
    assert environment.action_space.low[-1] == 2.0
    assert environment.action_space.high[-1] == 10.0
    assert environment.observation_space.shape == (16,)
    assert jnp.isclose(observation[-1], (385.0 / 24.0) / HANDLE_LIMITS["q_w"][1])


@pytest.mark.parametrize("site", AIR_TEMPERATURE_SITES)
def test_recorded_weather_temperature_runs_for_each_site(site: str, float64: None) -> None:
    """
    Each recorded site's converted series yields the expected bound hourly temperature.
    """
    del float64
    series = jnp.asarray(wastewater_temperature(air_temperature_record(site)))
    config = BSM1AvNConfig(temperature=RecordedTemperature(series, start_day=200))
    start = 200 * 24
    temperature = _temperature(config, jnp.asarray(15.0), jnp.asarray(start), jnp.asarray(0.5))
    expected = (series[start] + series[start + 1]) / 2.0
    assert jnp.isfinite(temperature)
    assert 5.0 <= temperature <= 35.0
    assert jnp.allclose(temperature, expected, atol=0.05, rtol=0.0)


def test_recorded_weather_start_day_is_random_or_fixed(seeded_initial_state: BSM1AvNInitialState, float64: None) -> None:
    """
    Recorded weather reset chooses whole random days or preserves the configured fixed day.
    """
    del float64
    series = jnp.asarray(wastewater_temperature(air_temperature_record("edmonton")))
    random_environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=seeded_initial_state, temperature=RecordedTemperature(series), sensor_noise=False)
    )
    params = random_environment.default_params()
    random_phases = jnp.asarray(
        [random_environment.reset(jax.random.key(seed), params)[1].scenario_state.temperature_phase for seed in (10, 11)]
    )
    fixed_environment = make_bsm1_avn_environment(
        BSM1AvNConfig(
            initial_state=seeded_initial_state,
            temperature=RecordedTemperature(series, start_day=123),
            sensor_noise=False,
        )
    )
    fixed_params = fixed_environment.default_params()
    fixed_phases = jnp.asarray(
        [fixed_environment.reset(jax.random.key(seed), fixed_params)[1].scenario_state.temperature_phase for seed in (12, 13)]
    )

    assert jnp.allclose(random_phases / 24.0, jnp.floor(random_phases / 24.0))
    assert random_phases[0] != random_phases[1]
    assert jnp.array_equal(fixed_phases, jnp.asarray((123.0 * 24.0, 123.0 * 24.0)))


def test_vmapped_recorded_series_matches_scalar_temperature_steps(float64: None) -> None:
    """
    Vmapped bound recorded-temperature evaluations match independent scalar evaluations.
    """
    del float64
    sites = ("edmonton", "phoenix")
    series = jnp.stack([jnp.asarray(wastewater_temperature(air_temperature_record(site))) for site in sites])
    phases = jnp.asarray((200.0 * 24.0, 2_000.0 * 24.0))

    def evaluate(values: jax.Array, phase: jax.Array) -> jax.Array:
        config = BSM1AvNConfig(temperature=RecordedTemperature(values, start_day=0))
        return _temperature(config, jnp.asarray(15.0), phase, jnp.asarray(0.5))

    batched = jax.jit(jax.vmap(evaluate))(series, phases)
    scalar = jnp.stack([jax.jit(evaluate)(values, phase) for values, phase in zip(series, phases, strict=True)])

    assert jnp.allclose(batched, scalar, rtol=1e-12, atol=1e-12)
    assert batched[0] != batched[1]
