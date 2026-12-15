from collections.abc import Iterator
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from process_control.integration import Integrator
from process_control.model import Handle
from process_control.plants.activated_sludge import BSM1_LAYOUT
from process_control.scenarios.tabular_influent import NO_RANDOMIZATION
from process_control.units.asmg1.schema import ASMG1_SCHEMA
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import BSM1AvNEnvironment, _exogenous, make_bsm1_avn_environment
from process_control_benchmarks.bsm1_avn.initial_state import BSM1AvNInitialState


@pytest.fixture(scope="module")
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def default_environment(float64: None) -> BSM1AvNEnvironment:
    """Build the default bound environment and its thirty-day ASMG1 pre-run state."""
    del float64
    dry = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    return make_bsm1_avn_environment(BSM1AvNConfig(influent=dry, sensor_noise=False))


def test_bound_default_initial_state_retains_aob_and_nitrification(
    default_environment: BSM1AvNEnvironment,
) -> None:
    """
    The bound default pre-run retains AOB inventory, oxidized nitrogen and ammonia removal.
    """
    state = default_environment.config.initial_state
    assert isinstance(state, BSM1AvNInitialState)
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
    default_environment: BSM1AvNEnvironment, float64: None
) -> None:
    """
    The selected bound integrator tracks RK4/1024 for one plant interval.
    """
    del float64
    initial = default_environment.config.initial_state
    assert isinstance(initial, BSM1AvNInitialState)
    dry = replace(NO_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    action_values = {
        "do_setpoint": jnp.asarray(2.0),
        "aerated_fraction": jnp.asarray(1.0),
        "carbon_flow": jnp.asarray(0.0),
        "q_w": jnp.asarray(385.0 / 24.0),
    }
    action = {f"do_setpoint_{index}": jnp.asarray(2.0) for index in (3, 4, 5)} | {
        "carbon_flow": jnp.asarray(0.0)
    }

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
