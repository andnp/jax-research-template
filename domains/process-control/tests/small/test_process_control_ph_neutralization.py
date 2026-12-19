from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.disturbances.generator import DisturbanceSpec
from process_control.disturbances.types import DISTURBANCE_RAIN_STORM
from process_control.instrumentation import ResponseAnalyzerParams
from process_control.model import Handle, Params
from process_control.scenarios.pulse_train import PulseTrainParams
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig
from process_control_benchmarks.ph_neutralization.environment import _make_metrics, make_ph_neutralization_environment
from process_control_benchmarks.ph_neutralization.instruments import PumpInstrumentParams
from process_control_benchmarks.ph_neutralization.scenario import PhMetrics, PhScenarioParams, PhScenarioState

PUMP_1 = "stage_1.naoh_1_mol_per_h"


def _rollout(
    config: PhNeutralizationConfig,
    action: jax.Array,
    steps: int,
    seed: int = 0,
) -> tuple[dict[str, jax.Array], jax.Array, jax.Array]:
    environment = make_ph_neutralization_environment(config)
    params = environment.default_params()
    reset_key, step_root = jax.random.split(jax.random.PRNGKey(seed))
    _, initial_state = environment.reset(reset_key, params)
    keys = jax.random.split(step_root, steps)

    def transition(
        state: EnvState[Handle, PhScenarioState], key: jax.Array
    ) -> tuple[EnvState[Handle, PhScenarioState], tuple[dict[str, jax.Array], jax.Array, jax.Array]]:
        _, next_state, reward, done, info = environment.step(key, state, action, params)
        return next_state, (info, reward, done)

    def run(state: EnvState[Handle, PhScenarioState], step_keys: jax.Array):
        return jax.lax.scan(transition, state, step_keys)

    _, (info, rewards, dones) = jax.jit(run)(initial_state, keys)
    return info, rewards, dones


class TestBoundEnvironment:
    def test_reset_step_and_jit_shapes(self) -> None:
        """
        The bound benchmark exposes finite five-feature observations and two pump actions.
        """
        environment = make_ph_neutralization_environment()
        params = environment.default_params()
        observation, state = environment.reset(jax.random.PRNGKey(0), params)
        result = jax.jit(environment.step)(jax.random.PRNGKey(1), state, jnp.array((0.5, 0.2)), params)

        next_observation, next_state, reward, done, info = result
        assert observation.shape == next_observation.shape == (5,)
        assert reward.shape == done.shape == ()
        assert int(next_state.scenario_state.step_count) == 1
        assert jnp.all(jnp.isfinite(observation)) and jnp.all(jnp.isfinite(next_observation))
        assert info["realized_dose"].shape == (2,)
        assert not bool(info["held_last_good"])

    def test_bound_pump_reports_line_delay_and_turndown(self, STEADY: PhNeutralizationConfig) -> None:
        """
        The bound metering pump delays delivered dose and enforces its stable low-output floor.
        """
        config = replace(STEADY, dose_line_delay=0.75, turndown=1000.0)
        environment = make_ph_neutralization_environment(config)
        params = environment.default_params()
        _, state = environment.reset(jax.random.PRNGKey(20), params)
        _, state, _, _, first = environment.step(jax.random.PRNGKey(21), state, jnp.array((0.8, 0.3)), params)
        _, state, _, _, second = environment.step(jax.random.PRNGKey(22), state, jnp.array((0.8, 0.3)), params)
        assert jnp.allclose(first["realized_dose"], jnp.array((0.8, 0.3)))
        assert jnp.allclose(second["realized_dose"], jnp.array((0.8, 0.3)))
        assert jnp.allclose(first["naoh_cost"], config.naoh_price_per_kg * 0.04 * 1.1 * config.dt)
        immediate = make_ph_neutralization_environment(replace(config, dose_line_delay=0.0))
        _, immediate_state = immediate.reset(jax.random.PRNGKey(20), immediate.default_params())
        _, _, _, _, immediate_info = immediate.step(
            jax.random.PRNGKey(21), immediate_state, jnp.array((0.8, 0.3)), immediate.default_params()
        )
        assert not jnp.allclose(first["reference_ph_1"], immediate_info["reference_ph_1"])

        _, low_state = environment.reset(jax.random.PRNGKey(23), params)
        _, low_state, _, _, stopped = environment.step(
            jax.random.PRNGKey(24), low_state, jnp.array((0.001, 0.0)), params
        )
        _, low_state, _, _, starting = environment.step(
            jax.random.PRNGKey(25), low_state, jnp.array((0.0011, 0.0)), params
        )
        _, _, _, _, running = environment.step(
            jax.random.PRNGKey(26), low_state, jnp.array((0.0011, 0.0)), params
        )
        assert stopped["realized_dose"][0] == 0.0
        assert starting["realized_dose"][0] == pytest.approx(config.pump_1_max / config.turndown)
        assert running["realized_dose"][0] == pytest.approx(config.pump_1_max / config.turndown)

    def test_instrument_params_override_pump_capacity(self, STEADY: PhNeutralizationConfig) -> None:
        """
        A traced instrument parameter controls the bound pump's discharge limit.
        """
        environment = make_ph_neutralization_environment(STEADY)
        params = environment.default_params()
        instruments = dict(params.model_params.instruments)
        pump_params = instruments[PUMP_1]
        if not isinstance(pump_params, PumpInstrumentParams):
            raise TypeError("pump_1 instrument params must be PumpInstrumentParams")
        instruments[PUMP_1] = replace(pump_params, max_output=jnp.asarray(0.4))
        model_params = replace(params.model_params, instruments=instruments)
        params = replace(params, model_params=model_params)
        _, state = environment.reset(jax.random.PRNGKey(27), params)

        _, _, _, _, info = environment.step(
            jax.random.PRNGKey(28), state, jnp.asarray((1.5, 0.0)), params
        )

        assert jnp.allclose(info["realized_dose"][0], 0.4)

    def test_pump_delay_overrides_respect_static_history_capacity(self, STEADY: PhNeutralizationConfig) -> None:
        """
        A shorter traced delay changes plant response, while an excessive delay holds the step.
        """
        config = replace(STEADY, dose_line_delay=0.75)
        environment = make_ph_neutralization_environment(config)
        params = environment.default_params()
        _, state = environment.reset(jax.random.PRNGKey(29), params)
        instruments = dict(params.model_params.instruments)
        pump = instruments[PUMP_1]
        if not isinstance(pump, PumpInstrumentParams):
            raise TypeError("pump_1 instrument params must be PumpInstrumentParams")
        action = jnp.asarray((2.1, 0.9))
        key = jax.random.PRNGKey(30)
        step = jax.jit(environment.step)
        _, _, _, _, baseline_info = step(key, state, action, params)

        instruments[PUMP_1] = replace(pump, delay=jnp.asarray(0.25))
        short_delay_params = replace(params, model_params=replace(params.model_params, instruments=instruments))
        _, _, _, _, short_delay_info = step(key, state, action, short_delay_params)
        assert not jnp.allclose(baseline_info["reference_ph_1"], short_delay_info["reference_ph_1"])

        instruments[PUMP_1] = replace(pump, delay=jnp.asarray(1.0))
        excessive_delay_params = replace(params, model_params=replace(params.model_params, instruments=instruments))
        _, _, _, _, excessive_info = step(key, state, action, excessive_delay_params)
        assert bool(excessive_info["held_last_good"])

    def test_observation_dtype_follows_declared_space_with_x64_enabled(self, STEADY: PhNeutralizationConfig) -> None:
        """
        A float32-built environment clips converted flow and retains its space dtype under x64 JIT.
        """
        environment = make_ph_neutralization_environment(STEADY)
        params = environment.default_params()
        with jax.enable_x64(True):
            observation, state = environment.reset(jax.random.key(30), params)
            next_observation, _, _, _, info = jax.jit(environment.step)(
                jax.random.key(31), state, jnp.array((0.5, 0.2)), params
            )

        assert observation.dtype == environment.observation_space.dtype
        assert next_observation.dtype == environment.observation_space.dtype
        assert not bool(info["held_last_good"])

    def test_reward_uses_declared_ideal_sensor_not_noisy_measurement(self, STEADY: PhNeutralizationConfig) -> None:
        """
        Sensor noise changes measurement but the ideal stage-two analyzer drives reward.
        """
        quiet = replace(STEADY, ph_noise_std=0.0)
        noisy = replace(STEADY, ph_noise_std=0.5)
        quiet_info, quiet_reward, _ = _rollout(quiet, jnp.array((0.8, 0.3)), 16)
        noisy_info, noisy_reward, _ = _rollout(noisy, jnp.array((0.8, 0.3)), 16)

        assert jnp.array_equal(quiet_reward, noisy_reward)
        assert jnp.array_equal(quiet_info["reference_ph_2"], noisy_info["reference_ph_2"])
        assert not jnp.array_equal(quiet_info["measured_ph_2"], noisy_info["measured_ph_2"])
        assert jnp.allclose(quiet_reward, -(quiet_info["band_cost"] + quiet_info["naoh_cost"]))

    def test_bounded_two_stage_feedback_moves_toward_and_holds_targets(self, STEADY: PhNeutralizationConfig) -> None:
        """
        A bounded pH feedback controller reaches its two targets and keeps both stages stable.
        """
        environment = make_ph_neutralization_environment(STEADY)
        params = environment.default_params()
        initial_observation, initial_state = environment.reset(jax.random.PRNGKey(3), params)

        def transition(carry: tuple[EnvState[Handle, PhScenarioState], jax.Array], key: jax.Array):
            state, observation = carry
            current_ph = observation[:2] * 14.0
            action = jnp.clip(
                jnp.array((0.16, 0.05))
                + jnp.array((0.02, 0.03)) * (jnp.array((5.8, 7.2)) - current_ph),
                0.0,
                jnp.array((2.1, 0.9)),
            )
            observation, next_state, _reward, _done, info = environment.step(
                key,
                state,
                action,
                params,
            )
            return (next_state, observation), (observation, info["reference_ph_1"], info["reference_ph_2"])

        _, (observations, ph_1, ph_2) = jax.lax.scan(
            transition,
            (initial_state, initial_observation),
            jax.random.split(jax.random.PRNGKey(4), 180),
        )
        assert jnp.all(jnp.isfinite(observations))
        assert jnp.abs(jnp.mean(ph_1[-20:]) - 5.8) < 0.6
        assert jnp.abs(jnp.mean(ph_2[-20:]) - 7.2) < 0.8
        assert jnp.std(ph_1[-20:]) < 0.2
        assert jnp.std(ph_2[-20:]) < 0.2


@pytest.mark.parametrize("action", [jnp.array((0.0, 0.0)), jnp.array((2.1, 0.9))])
def test_extreme_doses_produce_finite_stage_two_reference_pH(action: jax.Array, STEADY: PhNeutralizationConfig) -> None:
    """
    Both pump extremes retain finite pH and valid flow over repeated intervals.
    """
    info, _rewards, dones = _rollout(STEADY, action, 32)
    assert not jnp.any(dones)
    assert jnp.all(jnp.isfinite(info["reference_ph_1"]))
    assert jnp.all(jnp.isfinite(info["reference_ph_2"]))
    assert jnp.allclose(info["flow"], 50.0)


def test_reset_alkalinity_draw_and_override_reach_initial_reactors(STEADY: PhNeutralizationConfig) -> None:
    """
    Reset draws and caller overrides determine both initial reactor alkalinities.
    """
    config = replace(STEADY, alk_drift_clip=1.0)
    environment = make_ph_neutralization_environment(config)
    params = environment.default_params()
    first_observation, first_state = environment.reset(jax.random.PRNGKey(40), params)
    second_observation, second_state = environment.reset(jax.random.PRNGKey(41), params)
    first_plant = environment.model.inspect(first_state.handle)["plant.stage_1"].value
    second_plant = environment.model.inspect(second_state.handle)["plant.stage_1"].value
    if not isinstance(first_plant, jax.Array) or not isinstance(second_plant, jax.Array):
        raise TypeError("stage_1 inspection must contain a JAX array")

    overridden_scenario = replace(params.scenario_params, alk_mean=jnp.asarray(5.0))
    overridden_params = replace(params, scenario_params=overridden_scenario)
    _, overridden_state = environment.reset(jax.random.PRNGKey(42), overridden_params)
    overridden_plant = environment.model.inspect(overridden_state.handle)["plant.stage_1"].value
    if not isinstance(overridden_plant, jax.Array):
        raise TypeError("stage_1 inspection must contain a JAX array")
    expected = jnp.clip(
        overridden_scenario.alk_mean + overridden_state.scenario_state.alk_drift,
        overridden_scenario.alk_min,
        overridden_scenario.alk_max,
    )

    assert not jnp.array_equal(first_plant[1], second_plant[1])
    assert jnp.allclose(overridden_plant[1], expected)
    assert jnp.all(jnp.isfinite(first_observation)) and jnp.all(jnp.isfinite(second_observation))


def test_noise_and_disturbances_keep_observations_inside_the_declared_space(STEADY: PhNeutralizationConfig) -> None:
    """
    Clipped noisy sensors remain inside the observation bounds during a rain event.
    """
    config = replace(
        STEADY,
        flow_noise_std=20.0,
        ph_noise_std=0.5,
        flow_slug=PulseTrainParams(1.0, 2.0, 5.0, 5.0),
        disturbance_specs=(DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.0, 10.0, 3.0),),
    )
    environment = make_ph_neutralization_environment(config)
    params = environment.default_params()
    observation, state = environment.reset(jax.random.PRNGKey(50), params)
    disturbance_state = state.scenario_state.disturbance_state
    disturbance_state = replace(
        disturbance_state,
        remaining_steps=disturbance_state.remaining_steps.at[0].set(4),
        magnitudes=disturbance_state.magnitudes.at[0].set(10.0),
        type_ids=disturbance_state.type_ids.at[0].set(DISTURBANCE_RAIN_STORM),
        active_magnitudes=disturbance_state.active_magnitudes.at[1].set(10.0),
    )
    state = replace(
        state,
        scenario_state=replace(state.scenario_state, disturbance_state=disturbance_state),
    )
    assert bool(environment.observation_space.contains(observation))

    def transition(
        carry: EnvState[Handle, PhScenarioState], key: jax.Array
    ) -> tuple[EnvState[Handle, PhScenarioState], tuple[jax.Array, jax.Array]]:
        next_observation, next_state, _reward, _done, info = environment.step(
            key, carry, jnp.asarray((0.2, 0.1)), params
        )
        return next_state, (next_observation, info["event_flow"])

    def run_scan(carry: EnvState[Handle, PhScenarioState], keys: jax.Array):
        return jax.lax.scan(transition, carry, keys)

    _, (observations, event_flows) = jax.jit(run_scan)(
        state, jax.random.split(jax.random.PRNGKey(51), 3)
    )
    assert jnp.all(jax.vmap(environment.observation_space.contains)(observations))
    assert jnp.allclose(event_flows, 100.0)


def test_same_seed_reproduces_the_complete_noisy_trajectory(STEADY: PhNeutralizationConfig) -> None:
    """
    Reset and interval keys reproduce the same sensor and reward trajectory.
    """
    config = replace(STEADY, ph_noise_std=0.2, flow_noise_std=2.0)
    action = jnp.asarray((0.4, 0.2))
    first_info, first_reward, first_done = _rollout(config, action, 8, seed=52)
    second_info, second_reward, second_done = _rollout(config, action, 8, seed=52)

    assert all(bool(value) for value in jax.tree.leaves(jax.tree.map(jnp.array_equal, first_info, second_info)))
    assert jnp.array_equal(first_reward, second_reward)
    assert jnp.array_equal(first_done, second_done)


def test_flow_noise_changes_measured_flow(STEADY: PhNeutralizationConfig) -> None:
    """
    Configured flow-meter noise changes readings without changing the quiet baseline.
    """
    quiet_info, _, _ = _rollout(STEADY, jnp.zeros((2,)), 8, seed=53)
    noisy_info, _, _ = _rollout(replace(STEADY, flow_noise_std=8.0), jnp.zeros((2,)), 8, seed=53)

    assert not jnp.array_equal(quiet_info["flow"], noisy_info["flow"])


def test_jitted_rollout_noise_matches_configured_standard_deviation(STEADY: PhNeutralizationConfig) -> None:
    """With zero pH lag, residual standard deviations stay within four sampling standard errors.

    For 512 independent Gaussian samples, the sample-standard-deviation standard error is approximately
    sigma / sqrt(2 * (n - 1)); four standard errors give the acceptance bound. The flow ceiling is above
    the steady value so range clipping cannot reduce its measured noise, and both flow values are in L/min.
    """
    sample_count = 512
    config = replace(STEADY, max_flow=90.0, ph_t90_min=0.0, ph_noise_std=0.5, flow_noise_std=4.0)
    info, _, _ = _rollout(config, jnp.asarray((0.16, 0.05)), sample_count, seed=54)
    assert not jnp.any(info["held_last_good"])
    ph_residual = info["measured_ph_2"] - info["reference_ph_2"]
    flow_reference = jnp.asarray(config.mean_flow * 60.0 / 1000.0)
    flow_residual = info["flow"] - flow_reference
    expected_std = {
        "pH": config.ph_noise_std,
        "flow": config.flow_noise_std,
    }
    residuals = {"pH": ph_residual, "flow": flow_residual}
    for name, residual in residuals.items():
        measured_std = jnp.std(residual, ddof=1)
        bound = 4.0 * expected_std[name] / jnp.sqrt(2.0 * (sample_count - 1))
        assert jnp.abs(measured_std - expected_std[name]) <= bound


def test_reward_distinguishes_band_and_margin_violations(STEADY: PhNeutralizationConfig) -> None:
    """
    Under-band, over-band, and margin-only states produce their declared violations.
    """
    config = STEADY
    constants = {
        "band_low": jnp.asarray(config.band_low),
        "band_high": jnp.asarray(config.band_high),
        "margin_low": jnp.asarray(4.0),
        "margin_high": jnp.asarray(11.0),
        "band_penalty": jnp.asarray(config.band_penalty),
    }
    source = {name: jnp.asarray(0.0) for name in ("acid", "alkalinity", "flow_pulse", "acid_pulse", "event_flow")}

    def metrics(
        reference_ph: float, selected_constants: Mapping[str, jax.Array] = constants
    ) -> PhMetrics:
        sensors = {
            "ph_1_reference": jnp.asarray(7.0),
            "ph_2_reference": jnp.asarray(reference_ph),
            "ph_1": jnp.asarray(7.0),
            "ph_2": jnp.asarray(reference_ph),
            "flow": jnp.asarray(3.0),
            "pump_1": jnp.asarray(0.0),
            "pump_2": jnp.asarray(0.0),
        }
        return _make_metrics(sensors, source, config, selected_constants, jnp.float32)

    under = metrics(5.0)
    over = metrics(10.0)
    margin_constants = constants | {"margin_low": jnp.asarray(7.5), "margin_high": jnp.asarray(8.5)}
    margin_only = metrics(7.2, margin_constants)

    assert under.band_violation == 1.0 and under.margin_violation == 0.0
    assert over.band_violation == 1.0 and over.margin_violation == 0.0
    assert margin_only.band_violation == 0.0 and margin_only.margin_violation > 0.0


def test_alkalinity_bounds_remain_finite_at_both_pump_extremes(STEADY: PhNeutralizationConfig) -> None:
    """
    Both alkalinity limits remain numerically valid with pumps stopped or at capacity.
    """
    environment = make_ph_neutralization_environment(STEADY)
    defaults = environment.default_params()
    scenario_params = (
        replace(defaults.scenario_params, alk_mean=defaults.scenario_params.alk_min, alk_drift_clip=jnp.asarray(0.0)),
        replace(defaults.scenario_params, alk_mean=defaults.scenario_params.alk_max, alk_drift_clip=jnp.asarray(0.0)),
    )
    model_params = (defaults.model_params,) * 4
    env_params = tuple(
        replace(defaults, model_params=mp, scenario_params=sp)
        for sp, mp in zip((scenario_params[0], scenario_params[0], scenario_params[1], scenario_params[1]), model_params, strict=True)
    )
    def stack_arrays(*values: jax.Array) -> jax.Array:
        return jnp.stack(values)

    batched_params = jax.tree.map(stack_arrays, *env_params)
    keys = jax.random.split(jax.random.PRNGKey(79), 4)
    actions = jnp.asarray(((0.0, 0.0), (2.1, 0.9), (0.0, 0.0), (2.1, 0.9)))

    def rollout(
        key: jax.Array, current_params: EnvParams[Params, PhScenarioParams], action: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        _, state = environment.reset(key, current_params)
        observation, _, _, _, info = environment.step(key, state, action, current_params)
        return observation, info["reference_ph_1"], info["reference_ph_2"]

    observations, ph_1, ph_2 = jax.jit(jax.vmap(rollout))(keys, batched_params, actions)

    assert jnp.all(jnp.isfinite(observations))
    assert jnp.all(jnp.isfinite(ph_1)) and jnp.all(jnp.isfinite(ph_2))


def test_failed_sensor_step_holds_last_good_metrics_and_continues(STEADY: PhNeutralizationConfig) -> None:
    """
    A failed sensor step returns zero reward and preserves the last good state for retry.
    """
    environment = make_ph_neutralization_environment(STEADY)
    params = environment.default_params()
    observation, state = environment.reset(jax.random.PRNGKey(80), params)
    instrument_params = dict(params.model_params.instruments)
    ph_params = instrument_params["ph_2"]
    if not isinstance(ph_params, ResponseAnalyzerParams):
        raise TypeError("ph_2 instrument params must be ResponseAnalyzerParams")
    instrument_params["ph_2"] = replace(ph_params, noise_std=jnp.asarray(jnp.nan))
    model_params = replace(params.model_params, instruments=instrument_params)
    failing_params = replace(params, model_params=model_params)

    next_observation, next_state, reward, done, info = environment.step(
        jax.random.PRNGKey(81), state, jnp.zeros((2,)), failing_params
    )

    assert not bool(done)
    assert bool(info["held_last_good"])
    assert reward == 0.0
    assert jnp.array_equal(info["measured_ph_2"], state.scenario_state.last_metrics.measured_ph_2)
    assert jnp.array_equal(next_observation, observation)
    assert next_state.scenario_state.step_count == state.scenario_state.step_count
    assert all(
        bool(jnp.array_equal(next_leaf, state_leaf))
        for next_leaf, state_leaf in zip(
            jax.tree.leaves(next_state.handle), jax.tree.leaves(state.handle), strict=True
        )
    )
    assert next_state.scenario_state.step_count == state.scenario_state.step_count
    assert jnp.all(jnp.isfinite(next_observation))
