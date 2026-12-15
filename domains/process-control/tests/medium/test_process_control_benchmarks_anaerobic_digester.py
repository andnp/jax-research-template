from collections.abc import Callable
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.instrumentation import ResponseAnalyzerParams
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle, Params
from process_control_benchmarks.anaerobic_digester.environment import (
    AnaerobicDigesterEnvironment,
    AnaerobicDigesterEnvironmentScenario,
    make_anaerobic_digester_environment,
)
from process_control_benchmarks.anaerobic_digester.scenario import AnaerobicDigesterScenarioParams
from process_control_benchmarks.environment import EnvParams, EnvState

type DigesterParams = EnvParams[Params, AnaerobicDigesterScenarioParams]
type DigesterState = EnvState[Handle, AnaerobicDigesterEnvironmentScenario]
type CompiledStep = Callable[
    [jax.Array, DigesterState, jax.Array, DigesterParams],
    tuple[jax.Array, DigesterState, jax.Array, jax.Array, dict[str, jax.Array]],
]


@pytest.fixture(scope="module")
def compiled_environment() -> tuple[AnaerobicDigesterEnvironment, DigesterParams, CompiledStep]:
    """Share one compiled bound-environment step across integration tests."""
    environment = make_anaerobic_digester_environment()
    params = environment.default_params()
    return environment, params, jax.jit(environment.step)


def _instrument_params(params: DigesterParams, noise: float) -> DigesterParams:
    instruments = dict(params.model_params.instruments)
    for name in ("feed_cod_analyzer", "biogas_analyzer", "vfa_analyzer", "ph_analyzer", "alkalinity_analyzer"):
        instrument = instruments[name]
        if not isinstance(instrument, ResponseAnalyzerParams):
            raise TypeError(f"instrument {name!r} must use analyzer parameters")
        instruments[name] = replace(instrument, noise_std=jnp.asarray(noise))
    return replace(params, model_params=replace(params.model_params, instruments=instruments))


def test_bound_step_commits_realized_feed_and_temperature(
    compiled_environment: tuple[AnaerobicDigesterEnvironment, DigesterParams, CompiledStep],
) -> None:
    """A compiled action commits successfully and reports actuator outputs."""
    environment, params, step = compiled_environment
    _, state = environment.reset(jax.random.PRNGKey(0), params)
    observation, _, reward, done, info = step(
        jax.random.PRNGKey(1), state, jnp.asarray([1.0, 1.0]), params
    )

    assert info["integration_status"] == AdvanceStatus.SUCCESS
    assert not info["held_last_good"]
    assert not done
    assert observation.shape == (7,)
    assert jnp.isfinite(reward)
    assert info["feed_flow"] == pytest.approx(environment.config.q_feed_max)
    assert info["temperature"] == pytest.approx(35.0 + environment.config.t_ramp_rate * environment.config.dt)


def test_analyzer_noise_does_not_change_reward(
    compiled_environment: tuple[AnaerobicDigesterEnvironment, DigesterParams, CompiledStep],
) -> None:
    """Reward uses ideal process readings while observations retain analyzer noise."""
    environment, default_params, step = compiled_environment
    quiet_params = _instrument_params(default_params, 0.0)
    noisy_params = _instrument_params(default_params, 500.0)
    key = jax.random.PRNGKey(5)
    _, quiet_state = environment.reset(key, quiet_params)
    _, noisy_state = environment.reset(key, noisy_params)
    action = jnp.asarray([0.7, 0.75])
    quiet = step(jax.random.PRNGKey(6), quiet_state, action, quiet_params)
    noisy = step(jax.random.PRNGKey(6), noisy_state, action, noisy_params)

    assert jnp.array_equal(quiet[2], noisy[2])
    assert jnp.all(jnp.isfinite(quiet[0]))
    assert jnp.all(jnp.isfinite(noisy[0]))
