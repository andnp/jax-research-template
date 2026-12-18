import json
from pathlib import Path

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.environment import ChlorineScenarioState, make_chlorine_environment
from process_control_benchmarks.environment import EnvState

type ChlorineState = EnvState[Handle, ChlorineScenarioState]


def test_chlorine_environment_runs_a_noise_free_trace_against_legacy() -> None:
    """Match pump and sample timing while measuring the continuous basin's numeric change."""
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/chlorine_legacy_noise_free.json").read_text())
    config = ChlorineBenchmarkConfig(
        flow_noise_std=0.0,
        flow_dropout_probability=0.0,
        residual_noise_std=0.0,
        residual_drift_std_per_sqrt_h=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
        disturbance_specs=(),
    )
    environment = make_chlorine_environment(config)
    params = environment.default_params()
    _observation, initial_state = environment.reset(jax.random.PRNGKey(fixture["seed"]), params)
    root_key = jax.random.PRNGKey(fixture["step_key_seed"])
    actions = jnp.asarray(fixture["actions_mg_per_l_as_cl2"])

    def advance(state: ChlorineState, values: tuple[jax.Array, jax.Array]) -> tuple[ChlorineState, jax.Array]:
        index, action = values
        key = jax.random.fold_in(root_key, index)
        _observation, next_state, reward, done, info = environment.step(key, state, jnp.reshape(action, (1,)), params)
        row = jnp.stack(
            (
                info["realized_dose"],
                info["measured_residual"],
                info["measured_flow"],
                reward,
                done.astype(jnp.float32),
                info["integration_status"].astype(jnp.float32),
            )
        )
        return next_state, row

    def rollout(state: ChlorineState):
        return jax.lax.scan(advance, state, (jnp.arange(96), actions))

    final_state, actual = jax.jit(rollout)(initial_state)
    expected = jnp.asarray(fixture["trace"])
    tolerances = (1e-6, 0.21)
    for old_column, tolerance in zip((0, 1), tolerances, strict=True):
        assert jnp.max(jnp.abs(actual[:, old_column] - expected[:, old_column])) <= tolerance
    # Float32 rounding differs across JAX versions by a few ulps at flows near 85.
    assert jnp.allclose(actual[:, 2], expected[:, 2], rtol=1e-6, atol=0.0)

    assert jnp.max(jnp.abs(actual[:, 3] - expected[:, 5])) <= 0.58
    assert jnp.array_equal(actual[:, 4], expected[:, 6])
    assert jnp.all(actual[:, 5] == AdvanceStatus.SUCCESS)
    assert not final_state.scenario_state.initial_status.held_last_good


def test_chlorine_environment_supports_jit_vmap_and_scan() -> None:
    """Compile reset and stepping, then batch independent lanes and scan time."""
    environment = make_chlorine_environment(
        ChlorineBenchmarkConfig(
            flow_noise_std=0.0,
            residual_noise_std=0.0,
            residual_drift_std_per_sqrt_h=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
        )
    )
    params = environment.default_params()
    def reset_one(key: jax.Array):
        return environment.reset(key, params)

    def step_one(key: jax.Array, state: ChlorineState, action: jax.Array):
        return environment.step(key, state, action, params)

    reset = jax.jit(reset_one)
    step = jax.jit(step_one)
    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    observations, states = jax.vmap(reset)(keys)
    actions = jnp.asarray(((4.0,), (6.0,)))
    next_observations, next_states, rewards, dones, infos = jax.vmap(step)(keys, states, actions)

    def advance(state: ChlorineState, index: jax.Array) -> tuple[ChlorineState, tuple[jax.Array, ...]]:
        observation, next_state, reward, done, _info = step(
            jax.random.fold_in(keys[0], index), state, actions[0]
        )
        return next_state, (observation, reward, done)

    def select_first_lane(value: jax.Array) -> jax.Array:
        return value[0]

    first_lane_state = jax.tree.map(select_first_lane, next_states)
    _final_state, scanned = jax.lax.scan(advance, first_lane_state, jnp.arange(3))

    assert observations.shape == (2, 4)
    assert next_observations.shape == (2, 4)
    assert rewards.shape == dones.shape == (2,)
    assert infos["integration_status"].shape == (2,)
    assert scanned[0].shape == (3, 4)
    assert jnp.all(jnp.isfinite(scanned[1]))


def test_chlorine_supervisory_controller_moves_residual_toward_target() -> None:
    """A bounded supervisory loop approaches its requested residual under quiet nominal conditions."""
    config = ChlorineBenchmarkConfig(
        controller_mode="supervisory",
        flow_noise_std=0.0,
        residual_noise_std=0.0,
        residual_drift_std_per_sqrt_h=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    environment = make_chlorine_environment(config)
    params = environment.default_params()
    _observation, initial_state = environment.reset(jax.random.PRNGKey(0), params)

    def advance(state: ChlorineState, index: jax.Array) -> tuple[ChlorineState, tuple[jax.Array, jax.Array]]:
        _observation, next_state, _reward, _done, info = environment.step(
            jax.random.fold_in(jax.random.PRNGKey(1), index),
            state,
            jnp.asarray((config.target_residual,)),
            params,
        )
        return next_state, (info["measured_residual"], info["realized_dose"])

    def rollout(state: ChlorineState):
        return jax.lax.scan(advance, state, jnp.arange(96))

    _state, (residual, dose) = jax.jit(rollout)(initial_state)

    initial_error = jnp.abs(residual[0] - config.target_residual)
    final_error = jnp.abs(jnp.mean(residual[-20:]) - config.target_residual)
    assert jnp.mean(residual[-20:]) > residual[0]
    assert final_error < initial_error
    assert jnp.all(dose >= config.pump_min_dose)
    assert jnp.all(dose <= config.pump_max_dose)
