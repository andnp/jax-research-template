from collections.abc import Iterator
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from process_control.benchmarks.bsm1 import BSM1State, make_bsm1_benchmark_with_layout
from process_control.benchmarks.bsm1_avn import BSM1AvNBenchmarkConfig as LegacyConfig
from process_control.benchmarks.bsm1_avn import avn_layout_with_carbon as legacy_layout
from process_control.benchmarks.bsm1_avn import make_bsm1_avn_config
from process_control.benchmarks.bsm1_avn_initial_state import BSM1AvNInitialState as LegacyInitialState
from process_control.integration import Integrator
from process_control.model import Handle
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import (
    AvNScenarioState,
    BSM1AvNEnvironment,
    _exogenous,
    make_bsm1_avn_environment,
)
from process_control_benchmarks.environment import EnvState


@pytest.fixture(scope="module")
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def reference_environment(float64: None) -> BSM1AvNEnvironment:
    """Build the default bound environment from its 30-day dry ASMG1 pre-run."""
    del float64
    dry = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    return make_bsm1_avn_environment(BSM1AvNConfig(influent=dry, sensor_noise=False))


def test_bound_default_initial_state_retains_aob_and_nitrification(
    reference_environment: BSM1AvNEnvironment,
) -> None:
    """The bound RK4/64 pre-run retains the legacy 30-day state's treatment behavior.

    Its ending AOB inventory and NOx level show that nitrifiers remain active.
    """
    state = reference_environment.config.initial_state
    assert state is not None
    assert all(
        isinstance(value, np.ndarray)
        for value in (state.reactors, state.layer_tss, state.settler_components, state.effluent_ammonium)
    )
    assert np.isfinite(state.reactors).all()
    assert np.isfinite(state.layer_tss).all()
    assert np.isfinite(state.settler_components).all()
    assert np.isfinite(state.effluent_ammonium)
    aob_index = ASMG1_SCHEMA.index("x_aob")
    final_aob_kg = np.sum(state.reactors[:, aob_index] * np.asarray(BSM1_LAYOUT.volumes)) / 1000.0
    final_nox = state.reactors[-1, ASMG1_SCHEMA.index("s_no2")] + state.reactors[-1, ASMG1_SCHEMA.index("s_no3")]

    assert final_aob_kg >= 600.0
    assert final_nox > 1.0
    assert state.effluent_ammonium < 13.0


def test_bound_etdrk4_six_matches_rk4_1024_for_one_interval(
    reference_environment: BSM1AvNEnvironment, float64: None
) -> None:
    """The selected bound setting tracks the high-resolution RK4 plant reference for one minute."""
    del float64
    initial = reference_environment.config.initial_state
    assert initial is not None
    dry = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    action_values = {
        "do_setpoint": jnp.asarray(2.0),
        "aerated_fraction": jnp.asarray(1.0),
        "carbon_flow": jnp.asarray(0.0),
        "q_w": jnp.asarray(385.0 / 24.0),
    }
    action = {f"do_setpoint_{index}": jnp.asarray(2.0) for index in (3, 4, 5)} | {"carbon_flow": jnp.asarray(0.0)}

    def advance(integrator: Integrator, substeps: int):
        config = BSM1AvNConfig(
            initial_state=initial,
            influent=dry,
            integrator=integrator,
            substeps=substeps,
            sensor_noise=False,
        )
        environment = make_bsm1_avn_environment(config)
        params = environment.default_params()
        _, state = environment.reset(jax.random.key(151), params)
        exogenous = _exogenous(
            config,
            environment.influent_params,
            state.scenario_state.influent,
            state.scenario_state.temperature_phase,
            jnp.asarray(0.0),
            action_values,
        )

        def step(handle: Handle):
            return environment.model.step(handle, action, exogenous, jax.random.key(152), params.model_params)

        result = jax.jit(step)(state.handle)
        jax.block_until_ready(result)
        return result

    candidate_handle, candidate_sensors, candidate_status = advance("etdrk4", 6)
    reference_handle, reference_sensors, reference_status = advance("rk4", 1024)
    candidate_state, _ = ravel_pytree(candidate_handle._state.plant)
    reference_state, _ = ravel_pytree(reference_handle._state.plant)

    assert candidate_status.integration_status == 0
    assert reference_status.integration_status == 0
    assert jnp.max(jnp.abs(candidate_state - reference_state)) <= 1e-2
    assert jnp.abs(candidate_sensors["stripped_n2o_n_kg"] - reference_sensors["stripped_n2o_n_kg"]) <= 1e-4


def test_bound_observations_match_legacy_over_96_dry_decisions(
    reference_environment: BSM1AvNEnvironment, float64: None
) -> None:
    """Noise-free hourly parity uses first-decision and decisions 48–96 maxima.

    The nitrate-only reactor-2 channel is compared in absolute concentration too.
    """
    del float64
    initial = reference_environment.config.initial_state
    assert initial is not None
    legacy_initial = LegacyInitialState(
        np.asarray(initial.reactors),
        np.asarray(initial.layer_tss),
        np.asarray(initial.settler_components),
        np.asarray(initial.effluent_ammonium),
    )
    dry = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    preset = LegacyConfig(initial_state=legacy_initial, influent=dry)
    legacy_config = make_bsm1_avn_config(preset, legacy_initial)
    legacy_config = replace(
        legacy_config,
        observations=tuple(
            replace(item, sensor=None if item.sensor is None else replace(item.sensor, noise_std=0.0))
            for item in legacy_config.observations
        ),
        drive_sensors={name: replace(sensor, noise_std=0.0) for name, sensor in legacy_config.drive_sensors.items()},
    )
    legacy_reset, legacy_step = make_bsm1_benchmark_with_layout(legacy_config, legacy_layout())
    legacy_state, legacy_initial_observation = legacy_reset(jax.random.PRNGKey(0))
    bound_params = reference_environment.default_params()
    bound_initial_observation, bound_state = reference_environment.reset(jax.random.PRNGKey(0), bound_params)
    actions = jnp.tile(jnp.asarray((2.0, 1.0, 0.0)), (96, 1))

    def run_legacy(initial_state: BSM1State, selected_actions: jax.Array):
        def advance(state: BSM1State, sample: tuple[jax.Array, jax.Array]):
            index, selected_action = sample
            next_state, observation, reward, failed, info = legacy_step(
                state, selected_action, jax.random.fold_in(jax.random.PRNGKey(1), index)
            )
            return next_state, (observation, reward, failed, info["integration_status"], info["q_a"], info["kla"])

        return jax.lax.scan(advance, initial_state, (jnp.arange(96), selected_actions))[1]

    def run_bound(
        initial_state: EnvState[Handle, AvNScenarioState], selected_actions: jax.Array
    ):
        def advance(
            state: EnvState[Handle, AvNScenarioState], sample: tuple[jax.Array, jax.Array]
        ):
            index, selected_action = sample
            observation, next_state, reward, failed, info = reference_environment.step(
                jax.random.fold_in(jax.random.PRNGKey(1), index), state, selected_action, bound_params
            )
            return next_state, (observation, reward, failed, info["integration_status"])

        return jax.lax.scan(advance, initial_state, (jnp.arange(96), selected_actions))[1]

    legacy_trace = jax.jit(run_legacy)(legacy_state, actions)
    bound_trace = jax.jit(run_bound)(bound_state, actions)
    legacy_observations = np.asarray(legacy_trace[0])
    bound_observations = np.asarray(bound_trace[0])
    channel_scales = np.asarray((10.0, 10.0, 10.0, 3.0, 10.0, 1000.0, 10.0, 10.0, 30.0, 1.0, 1.0, 25.0, 3.0, 1.0, 5.0 / 24.0))

    assert jnp.allclose(legacy_initial_observation, bound_initial_observation, rtol=0.0, atol=1e-7)
    assert jnp.all(legacy_trace[3] == 0)
    assert jnp.all(bound_trace[3] == 0)
    for start, end, nitrate_abs_limit in ((0, 1, 0.25), (47, 96, 0.13)):
        absolute = np.max(np.abs(bound_observations[start:end] - legacy_observations[start:end]), axis=0)
        reference = np.maximum(np.max(np.abs(legacy_observations[start:end]), axis=0), 1e-12)
        relative = absolute / reference
        assert all(relative[index] < 0.01 for index in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
        assert relative[4] < 0.01 or absolute[4] * channel_scales[4] < nitrate_abs_limit
    assert np.max(np.abs(bound_observations[47:96, 7:9] - legacy_observations[47:96, 7:9])) < 0.01
