from collections.abc import Mapping
from dataclasses import dataclass

import jax
import numpy as np
import pytest
from process_control_benchmarks.environment import Environment
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, BenchmarkEntry, create_environment


@dataclass(frozen=True)
class _ContractTrace:
    environment: Environment
    reset_observation: jax.ShapeDtypeStruct
    step_observation: jax.ShapeDtypeStruct
    reward: jax.ShapeDtypeStruct
    done: jax.ShapeDtypeStruct
    info: Mapping[str, jax.ShapeDtypeStruct]


def _trace_contract(entry: BenchmarkEntry) -> _ContractTrace:
    with jax.enable_x64(entry.requires_x64):
        environment = create_environment(entry, {})
        assert isinstance(environment, Environment)
        params = environment.default_params()
        action_space = environment.action_space
        mid_range_action = (np.asarray(action_space.low) + np.asarray(action_space.high)) / 2

        def reset_then_step(key: jax.Array, action: jax.Array):
            reset_observation, state = environment.reset(key, params)
            step_observation, _next_state, reward, done, info = environment.step(key, state, action, params)
            return reset_observation, step_observation, reward, done, info

        reset_observation, step_observation, reward, done, info = jax.eval_shape(
            reset_then_step, jax.random.PRNGKey(0), mid_range_action
        )
    return _ContractTrace(environment, reset_observation, step_observation, reward, done, info)


@pytest.fixture(scope="module", params=BENCHMARK_REGISTRY, ids=[entry.name for entry in BENCHMARK_REGISTRY])
def contract_trace(request: pytest.FixtureRequest) -> _ContractTrace:
    entry: BenchmarkEntry = request.param
    return _trace_contract(entry)


def test_action_space_bounds_are_finite_and_ordered(contract_trace: _ContractTrace) -> None:
    """Action bounds are finite, share the action shape, and have low strictly below high.

    The bridge and gymnax-style callers clip and sample actions with these bounds.
    """
    space = contract_trace.environment.action_space
    low = np.asarray(space.low)
    high = np.asarray(space.high)

    assert low.shape == space.shape
    assert high.shape == space.shape
    assert np.all(np.isfinite(low))
    assert np.all(np.isfinite(high))
    assert np.all(low < high)


def test_reset_observation_matches_observation_space(contract_trace: _ContractTrace) -> None:
    """Reset returns an observation whose shape and dtype match the declared observation space."""
    expected = contract_trace.environment.observation_space
    observation = contract_trace.reset_observation

    assert observation.shape == expected.shape
    assert observation.dtype == expected.dtype


def test_step_returns_observation_scalar_reward_and_bool_done(contract_trace: _ContractTrace) -> None:
    """A mid-range action steps to an observation in the declared space, with a scalar reward and boolean done.

    The bridge reports done as the terminated flag, so its dtype and rank must be exact.
    """
    expected = contract_trace.environment.observation_space

    assert contract_trace.step_observation.shape == expected.shape
    assert contract_trace.step_observation.dtype == expected.dtype
    assert contract_trace.reward.shape == ()
    assert contract_trace.done.shape == ()
    assert contract_trace.done.dtype == np.dtype(bool)


def test_step_info_carries_terminal_observation_for_the_bridge(contract_trace: _ContractTrace) -> None:
    """Step info includes terminal_observation with the observation's shape and dtype.

    The bridge reads info["terminal_observation"] on every step. A benchmark that omits it,
    as membrane_fouling once did, cannot run through the bridge at all.
    """
    expected = contract_trace.environment.observation_space
    info = contract_trace.info

    assert "terminal_observation" in info, "the bridge reads info['terminal_observation'] on every step"
    terminal_observation = info["terminal_observation"]
    assert terminal_observation.shape == expected.shape
    assert terminal_observation.dtype == expected.dtype
