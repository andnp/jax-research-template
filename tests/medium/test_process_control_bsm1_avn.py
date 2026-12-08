import dataclasses
from collections.abc import Iterator
from datetime import date

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from process_control.benchmarks.bsm1 import (
    BSM1_OPEN_LOOP_LAYER_TSS,
    HANDLE_LIMITS,
    BSM1State,
    RecordedTemperature,
    SeasonalTemperature,
    bsm1_action_space,
    make_bsm1_benchmark_with_layout,
)
from process_control.benchmarks.bsm1_avn import (
    AVN_OBSERVATIONS,
    AvNComplianceExtension,
    BSM1AvNBenchmarkConfig,
    avn_layout_with_carbon,
    bsm1_avn_action_bounds,
    decode_observation,
    encode_action,
    make_bsm1_avn_benchmark,
    make_bsm1_avn_config,
)
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState, avn_layout, seeded_reactors
from process_control.control_slots.sources import Open
from process_control.controllers.pi_controller import PIControllerState
from process_control.controllers.ratio import RatioParams
from process_control.controllers.sludge_age import dwa_a131_aerobic_sludge_age_days, dwa_a131_wastage_schedule
from process_control.feeds.air_temperature import AIR_TEMPERATURE_SITES, air_temperature_record
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.scenarios.temperature import wastewater_temperature
from process_control.strategies.avn_regmi_2014 import make_strategy as make_avn_strategy
from process_control.strategies.nh4_do_cascade import make_strategy as make_cascade_strategy
from process_control.units.asmg1.parameters import ASMG1Params


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_bsm1_avn_assembles_three_actions_and_complete_observations() -> None:
    """
    The ASMG1 preset runs one deterministic hour with compliance, cost and action observations.
    """
    reactors = jnp.asarray(seeded_reactors())
    layer_tss = jnp.asarray(BSM1_OPEN_LOOP_LAYER_TSS)
    settler_components = settled_state(avn_layout(), reactors, layer_tss)["settler"]
    seed = BSM1AvNInitialState(
        np.asarray(reactors), np.asarray(layer_tss), np.asarray(settler_components), np.asarray(0.0)
    )
    config = BSM1AvNBenchmarkConfig(initial_state=seed, influent=NO_RANDOMIZATION)
    low, high = bsm1_avn_action_bounds(config)
    reset, step = make_bsm1_avn_benchmark(config)
    state, observation = reset(jax.random.key(0))

    end, next_observation, reward, failed, info = jax.jit(step)(
        state, jnp.asarray([(lower + upper) / 2 for lower, upper in zip(low, high, strict=True)]), jax.random.key(1)
    )

    assert observation.shape == (15,)
    assert jnp.allclose(observation[9:11], jnp.asarray([0.0, 1.0]))
    assert 0.2 <= observation[11] <= 1.4
    assert next_observation.shape == (15,)
    angle = 2.0 * jnp.pi * (59.0 / 60.0) / 24.0
    assert jnp.allclose(next_observation[9:11], jnp.asarray([jnp.sin(angle), jnp.cos(angle)]))
    assert not failed
    assert jnp.isfinite(reward)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(end))
    assert set(("do_setpoint", "aerated_fraction", "carbon_flow_m3_h", "energy_eur", "n2o_eur")) <= set(info)
    assert make_bsm1_avn_config(config).integrator == "etdrk4"
    assert make_bsm1_avn_config(config).substeps == 6
    assert make_bsm1_avn_config(dataclasses.replace(config, substeps=12)).substeps == 12


def test_etdrk4_one_interval_tracks_fine_rk4() -> None:
    """Six-substep ETDRK4 tracks RK4-1024 for one AvN interval.

    This checks the flowsheet-provided species colors on the plant state.
    """
    base = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION, substeps=6)
    layout = avn_layout_with_carbon(base.biology_params)
    etdrk4_config = dataclasses.replace(
        make_bsm1_avn_config(base), intervals_per_step=1, substeps=6, integrator="etdrk4"
    )
    reference_config = dataclasses.replace(etdrk4_config, substeps=1024, integrator="rk4")
    reset_etdrk4, step_etdrk4 = make_bsm1_benchmark_with_layout(etdrk4_config, layout)
    reset_reference, step_reference = make_bsm1_benchmark_with_layout(reference_config, layout)
    state, _ = reset_etdrk4(jax.random.key(151))
    reference_state, _ = reset_reference(jax.random.key(151))
    action = jnp.asarray([2.0, 1.0, 0.0])
    key = jax.random.key(152)
    end, _, _, failed, info = jax.jit(step_etdrk4)(state, action, key)
    reference_end, _, _, reference_failed, reference_info = jax.jit(step_reference)(reference_state, action, key)
    state_difference = jnp.max(
        jnp.abs(ravel_pytree(end.plant)[0] - ravel_pytree(reference_end.plant)[0])
    )
    n2o_difference = jnp.abs(info["n2o_n_kg"] - reference_info["n2o_n_kg"])

    assert not failed
    assert not reference_failed
    assert state_difference <= 1e-2
    assert n2o_difference <= jnp.maximum(1e-4, jnp.abs(reference_info["n2o_n_kg"]) * 1e-3)


def test_projection_clipping_metric_is_opt_in() -> None:
    """The AvN info mapping exposes the projection diagnostic only when recording is enabled.

    This keeps the normal benchmark output unchanged while making the experiment trace observable.
    """
    config = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION)
    assembled = dataclasses.replace(make_bsm1_avn_config(config), record_projection_clipping=True)
    reset, step = make_bsm1_benchmark_with_layout(assembled, avn_layout_with_carbon(config.biology_params))
    state, _ = reset(jax.random.key(141))
    _, _, _, failed, info = jax.jit(step)(state, jnp.asarray([2.0, 1.0, 0.0]), jax.random.key(142))

    assert not failed
    assert jnp.isfinite(info["projection_clipped_reactor_n_kg"])
    assert info["projection_clipped_reactor_n_kg"] >= 0.0


def test_reward_scale_keeps_a_nonviolating_hour_near_unit_cost() -> None:
    """
    The measured recurring-cost scale produces an order-one reward before compliance levies apply.
    """
    dry = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    config = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=dry)
    reset, step = make_bsm1_avn_benchmark(config)
    state, _ = reset(jax.random.key(71))
    _, _, reward, failed, info = jax.jit(step)(state, jnp.asarray([2.0, 1.0, 0.0]), jax.random.key(72))

    assert not failed
    assert info["permit_levy_increment_eur"] == 0.0
    assert -3.0 <= reward <= -0.3


def _seed() -> BSM1AvNInitialState:
    reactors = jnp.asarray(seeded_reactors())
    layer_tss = jnp.asarray(BSM1_OPEN_LOOP_LAYER_TSS)
    settler_components = settled_state(avn_layout(), reactors, layer_tss)["settler"]
    return BSM1AvNInitialState(
        np.asarray(reactors), np.asarray(layer_tss), np.asarray(settler_components), np.asarray(0.0)
    )


def test_real_env_closes_one_assessed_two_hour_composite_after_three_hours() -> None:
    """
    The interval extension advances once per minute and closes one two-hour composite in three hours.
    """
    config = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION)
    reset, step = make_bsm1_avn_benchmark(config)
    state, _ = reset(jax.random.key(2))
    action = jnp.asarray([1.5, 0.65, 0.0])
    compiled_step = jax.jit(step)

    for hour in range(3):
        previous = state.extension_state
        state, _, _, failed, info = compiled_step(state, action, jax.random.key(hour + 3))
        assert not failed
        expected_cost = (
            state.extension_state["nh4_violation_count"]
            - previous["nh4_violation_count"]
            + state.extension_state["n_ges_violation_count"]
            - previous["n_ges_violation_count"]
        )
        assert info["constraint_cost"] == expected_cost

    assert state.extension_state["composite_count"] == 1
    assert state.extension_state["assessed_composite_count"] == 1


def test_new_calendar_year_restarts_levy_assessment_only() -> None:
    """A year boundary restarts levy inputs without erasing cumulative compliance scores."""
    config = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION)
    reset, _ = make_bsm1_avn_benchmark(config)
    plant_state, _ = reset(jax.random.key(81))
    extension = AvNComplianceExtension(avn_layout(), control_interval=1.0 / 60.0)
    before = {
        **plant_state.extension_state,
        "levy_assessment_year": jnp.asarray(2021, jnp.int32),
        "annual_n_ges_violation_count": jnp.asarray(4, jnp.int32),
        "annual_maximum_n_ges_exceedance_percent": jnp.asarray(20.0),
        "nh4_violation_count": jnp.asarray(7, jnp.int32),
        "n_ges_violation_count": jnp.asarray(9, jnp.int32),
        "assessed_composite_count": jnp.asarray(11, jnp.int32),
    }
    schema = avn_layout().biology.schema
    safe = jnp.zeros((len(schema.names),))
    violating = safe.at[schema.index("s_nh4")].set(20.0).at[schema.index("s_no3")].set(20.0)
    record = {
        "effluent_flow": jnp.asarray(1.0),
        "temperature": jnp.asarray(20.0),
        "action_aerated_fraction": jnp.asarray(1.0),
        "action_carbon_flow": jnp.asarray(0.0),
        "calendar_year": jnp.asarray(2022, jnp.int32),
    }
    at_boundary = extension.advance(before, {**record, "effluent": safe}, jnp.asarray(0.0), jnp.asarray(2.0))
    after_violation = extension.advance(at_boundary, {**record, "effluent": violating}, jnp.asarray(2.0), jnp.asarray(2.0))

    assert at_boundary["annual_n_ges_violation_count"] == 0
    assert at_boundary["annual_maximum_n_ges_exceedance_percent"] == 0.0
    assert at_boundary["nh4_violation_count"] == 7
    assert at_boundary["n_ges_violation_count"] == 9
    assert at_boundary["assessed_composite_count"] == 12
    assert after_violation["annual_n_ges_violation_count"] == 1
    assert after_violation["nh4_violation_count"] == 8
    assert after_violation["n_ges_violation_count"] == 10


def test_recorded_temperature_day_sets_the_levy_calendar_year() -> None:
    """The annual levy follows the date attached to the recorded weather day."""
    config = BSM1AvNBenchmarkConfig(
        initial_state=_seed(),
        influent=NO_RANDOMIZATION,
        temperature=RecordedTemperature(jnp.full((48,), 15.0), start_day=0, record_start_date=date(2021, 12, 31)),
    )
    reset, step = make_bsm1_avn_benchmark(config)
    state, _ = reset(jax.random.key(82))
    state = dataclasses.replace(state, time=jnp.asarray(23.0))

    state, _, _, failed, _ = jax.jit(step)(state, jnp.asarray([1.5, 0.65, 0.0]), jax.random.key(83))

    assert not failed
    assert jnp.allclose(state.time, 24.0)
    assert state.extension_state["levy_assessment_year"] == 2022, state.temperature_phase


def test_each_policy_decodes_and_encodes_two_real_environment_steps() -> None:
    """
    Every exported AvN strategy consumes decoded preset observations and emits actions in the env order.
    """
    config = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=NO_RANDOMIZATION)
    reset, step = make_bsm1_avn_benchmark(config)
    policies = (
        make_cascade_strategy(),
        make_avn_strategy(),
        make_avn_strategy(carbon=RatioParams((5.0 / 24.0) / 4.0, 0.0, 5.0 / 24.0)),
    )
    compiled_step = jax.jit(step)

    for policy_index, policy in enumerate(policies):
        plant_state, observation = reset(jax.random.key(10 + policy_index))
        controller_state = PIControllerState.create()
        for step_index in range(2):
            actions, controller_state = policy(decode_observation(observation, config), controller_state)
            plant_state, observation, _, failed, _ = compiled_step(
                plant_state, encode_action(actions, config), jax.random.key(20 + policy_index * 2 + step_index)
            )
            assert not failed
            assert observation.shape == (len(AVN_OBSERVATIONS),)


def test_preset_threads_custom_ph_biology_and_temperature_parameters() -> None:
    """
    An E0 pH sensitivity arm reaches ASMG1 kinetics and accepts constant 25 °C via zero seasonal amplitude.
    """
    biology_params = ASMG1Params(ph=6.8)
    temperature = SeasonalTemperature(mean=25.0, amplitude=0.0, phase=0.0)
    preset = BSM1AvNBenchmarkConfig(
        initial_state=_seed(), biology_params=biology_params, temperature=temperature, influent=NO_RANDOMIZATION
    )

    assembled = make_bsm1_avn_config(preset)

    assert isinstance(assembled.state_extension, AvNComplianceExtension)
    assert assembled.state_extension.layout.biology.kinetics_params.ph == 6.8
    assert assembled.temperature == temperature


def test_scheduled_wastage_matches_its_recorded_temperature() -> None:
    """A short AvN rollout applies DWA q_w from its recorded wastewater temperature."""
    temperature = SeasonalTemperature(mean=15.0, amplitude=0.0)
    wastage = dwa_a131_wastage_schedule(1.7, 385.0 / 24.0, 7.3155, 2.0 / 3.0, 0.0, HANDLE_LIMITS["q_w"][1])
    preset = BSM1AvNBenchmarkConfig(
        initial_state=_seed(), influent=NO_RANDOMIZATION, temperature=temperature, wastage=wastage
    )
    assembled = dataclasses.replace(make_bsm1_avn_config(preset), intervals_per_step=1)
    reset, step = make_bsm1_benchmark_with_layout(assembled, avn_layout_with_carbon(preset.biology_params))
    state, _ = reset(jax.random.key(501))
    action = jnp.asarray([2.0, 0.65, 0.0])

    state, _, _, failed_first, _ = step(state, action, jax.random.key(502))
    _, _, _, failed_second, info = step(state, action, jax.random.key(503))
    expected = dwa_a131_aerobic_sludge_age_days(info["temperature"], 1.7)
    expected = (385.0 / 24.0) * 7.3155 / (expected / (2.0 / 3.0))

    assert not failed_first
    assert not failed_second
    assert info["temperature"] == pytest.approx(15.0)
    assert info["q_w"] == pytest.approx(expected)


def test_open_wastage_appears_in_actions_and_observations() -> None:
    """Open q_w exposes its configured bounds and realized flow to the policy."""
    preset = BSM1AvNBenchmarkConfig(initial_state=_seed(), wastage=Open("q_w", 2.0, 10.0))
    assembled = make_bsm1_avn_config(preset)
    space = bsm1_action_space(assembled)
    reset, _ = make_bsm1_avn_benchmark(preset)
    _, observation = reset(jax.random.key(511))
    decoded = decode_observation(observation, preset)
    action = space.actions[space.names.index("q_w")]

    assert (action.low, action.high) == (2.0, 10.0)
    assert assembled.observations[-1].quantity == "q_w"
    assert jnp.isclose(decoded["q_w"], 385.0 / 24.0)


@pytest.mark.parametrize("site", AIR_TEMPERATURE_SITES)
def test_recorded_weather_temperature_runs_for_each_site(site: str) -> None:
    """AvN completes a short seeded rollout using each recorded site's wastewater temperature.

    A stored initial state avoids the long AvN pre-run for this integration check.
    """
    series = jnp.asarray(wastewater_temperature(air_temperature_record(site)))
    temperature = RecordedTemperature(series, start_day=200)
    config = BSM1AvNBenchmarkConfig(
        initial_state=_seed(),
        influent=NO_RANDOMIZATION,
        temperature=temperature,
    )
    reset, step = make_bsm1_avn_benchmark(config)
    state, _ = reset(jax.random.key(101))
    compiled_step = jax.jit(step)
    temperatures = []

    for hour in range(3):
        state, _, _, failed, info = compiled_step(state, jnp.asarray([2.0, 0.65, 0.0]), jax.random.key(hour + 102))
        assert not failed
        temperatures.append(info["temperature"])

    values = jnp.stack(temperatures)
    start = 200 * 24
    expected = jnp.asarray([(series[start + hour] + series[start + hour + 1]) / 2.0 for hour in range(3)])
    assert jnp.all(jnp.isfinite(values))
    assert jnp.all((values >= 5.0) & (values <= 35.0))
    assert jnp.allclose(values, expected, atol=0.05, rtol=0.0)


def test_recorded_weather_start_day_is_random_or_fixed() -> None:
    """Recorded weather starts on random whole days or the configured fixed day.

    Reset keys select dates only when the configuration leaves start_day unset.
    """
    series = jnp.asarray(wastewater_temperature(air_temperature_record("edmonton")))
    random_config = BSM1AvNBenchmarkConfig(initial_state=_seed(), temperature=RecordedTemperature(series))
    random_reset, _ = make_bsm1_avn_benchmark(random_config)
    first, _ = random_reset(jax.random.key(111))
    second, _ = random_reset(jax.random.key(112))
    random_days = jnp.asarray([first.temperature_phase, second.temperature_phase]) / 24.0

    fixed_config = BSM1AvNBenchmarkConfig(
        initial_state=_seed(), temperature=RecordedTemperature(series, start_day=123)
    )
    fixed_reset, _ = make_bsm1_avn_benchmark(fixed_config)
    fixed_days = jnp.asarray([fixed_reset(jax.random.key(seed))[0].temperature_phase for seed in (113, 114)]) / 24.0

    assert jnp.allclose(random_days, jnp.floor(random_days))
    assert random_days[0] != random_days[1]
    assert jnp.array_equal(fixed_days, jnp.asarray([123.0, 123.0]))


def test_vmapped_recorded_series_matches_scalar_temperature_steps() -> None:
    """Each lane reads its own converted site record and start day, matching scalar benchmark steps."""
    sites = ("edmonton", "phoenix")
    series = jnp.stack([jnp.asarray(wastewater_temperature(air_temperature_record(site))) for site in sites])
    start_days = jnp.asarray([200, 2_000])
    keys = jax.random.split(jax.random.key(311), len(sites))
    seed = _seed()
    base_config = BSM1AvNBenchmarkConfig(initial_state=seed, influent=NO_RANDOMIZATION, substeps=1)
    layout = avn_layout_with_carbon(base_config.biology_params)

    def one(series: jax.Array, start_day: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        avn_config = dataclasses.replace(
            base_config, temperature=RecordedTemperature(series, start_day=start_day)
        )
        config = dataclasses.replace(make_bsm1_avn_config(avn_config, initial_state=seed), intervals_per_step=1)
        reset, step = make_bsm1_benchmark_with_layout(config, layout)
        state, _ = reset(key)
        _, _, _, failed, info = step(state, jnp.asarray([2.0, 0.65, 0.0]), jax.random.fold_in(key, 1))
        return info["temperature"], failed

    batched = jax.jit(jax.vmap(one))(series, start_days, keys)
    scalar = [jax.jit(one)(values, day, key) for values, day, key in zip(series, start_days, keys, strict=True)]

    assert jnp.allclose(batched[0], jnp.stack([result[0] for result in scalar]), rtol=1e-12, atol=1e-12)
    assert jnp.array_equal(batched[1], jnp.stack([result[1] for result in scalar]))
    assert batched[0][0] != batched[0][1]


def test_storm_trace_keeps_n2o_and_nitrogen_emissions_bounded() -> None:
    """
    The 64-substep AvN preset remains physical over a storm day at both action extremes.
    """
    storm = dataclasses.replace(NO_RANDOMIZATION, profile_weights=(0.0, 0.0, 0.0, 1.0))
    preset = BSM1AvNBenchmarkConfig(initial_state=_seed(), influent=storm)
    assembled = dataclasses.replace(make_bsm1_avn_config(preset), intervals_per_step=1)
    layout = avn_layout_with_carbon(preset.biology_params)
    reset, step = make_bsm1_benchmark_with_layout(assembled, layout)
    actions = jnp.asarray([[3.0, 0.3, 5.0 / 24.0], [0.3, 1.0, 0.0]])
    reset_keys = jax.random.split(jax.random.key(41), actions.shape[0])

    def rollout(action: jax.Array, reset_key: jax.Array):
        state, _ = reset(reset_key)
        interval_keys = jax.random.split(reset_key, 24 * 60)

        def advance(state: BSM1State, key: jax.Array):
            next_state, _, _, failed, info = step(state, action, key)
            reactors = jnp.stack([next_state.plant[name] for name in layout.reactors])
            max_n2o = jnp.max(reactors[:, layout.biology.schema.index("s_n2o")])
            return next_state, (max_n2o, info["n2o_n_kg"], info["influent_n_kg"], failed)

        _, trace = jax.lax.scan(advance, state, interval_keys)
        peak_n2o, n2o_n, influent_n, failed = trace
        emission_factor = jnp.sum(n2o_n) / jnp.sum(influent_n)
        return jnp.max(peak_n2o), emission_factor, jnp.any(failed)

    maximum_n2o, emission_factor, failed = jax.jit(jax.vmap(rollout))(actions, reset_keys)

    assert not jnp.any(failed)
    assert jnp.all(maximum_n2o < 5.0)
    assert jnp.all(emission_factor < 0.05)
