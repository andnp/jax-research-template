from collections.abc import Iterator
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.model import Handle
from process_control.plants.activated_sludge import settled_state
from process_control.scenarios.tabular_influent import DEFAULT_RANDOMIZATION
from process_control_benchmarks.bsm1.model import OPEN_LOOP_LAYER_TSS
from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
from process_control_benchmarks.bsm1_avn.environment import (
    AvNScenarioState,
    make_bsm1_avn_environment,
)
from process_control_benchmarks.bsm1_avn.initial_state import (
    BSM1AvNInitialState,
    avn_layout_with_carbon,
    seeded_reactors,
)
from process_control_benchmarks.environment import EnvState


@pytest.fixture
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_jitted_hourly_decision_runs_with_asmg1_state(float64: None) -> None:
    """One compiled AvN decision keeps ASMG1 state finite and returns scored integrals.

    Noise is disabled and the seeded state avoids the 30-day initialization run.
    """
    del float64
    layout = avn_layout_with_carbon()
    reactors = jnp.asarray(seeded_reactors(), dtype=jnp.float64)
    layer_tss = jnp.asarray(OPEN_LOOP_LAYER_TSS, dtype=jnp.float64)
    settler = settled_state(layout, reactors, layer_tss)["settler"]
    initial_state = BSM1AvNInitialState(
        np.asarray(reactors),
        np.asarray(layer_tss),
        np.asarray(settler),
        np.asarray(0.0),
    )
    influent = replace(DEFAULT_RANDOMIZATION, profile_weights=(0.0, 1.0, 0.0, 0.0))
    environment = make_bsm1_avn_environment(
        BSM1AvNConfig(initial_state=initial_state, influent=influent, sensor_noise=False)
    )
    params = environment.default_params()
    observation, state = environment.reset(jax.random.key(0), params)
    action = jnp.asarray((2.0, 1.0, 0.0), dtype=jnp.float32)

    def step(
        key: jax.Array,
        current: EnvState[Handle, AvNScenarioState],
    ):
        return environment.step(key, current, action, params)

    compiled_step = jax.jit(step)
    next_observation, next_state, reward, done, info = compiled_step(jax.random.key(1), state)

    assert not bool(done)
    assert next_observation.shape == observation.shape == (15,)
    assert next_state.episode_step == 1
    assert jnp.isfinite(reward)
    assert jnp.all(jnp.isfinite(next_observation))
    assert jnp.isfinite(info["energy_eur"])
    assert jnp.isfinite(info["n2o_n_kg"])
