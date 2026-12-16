import importlib

import jax
import jax.numpy as jnp
import pytest
from process_control.benchmarks.registry import (
    BENCHMARK_REGISTRY,
    BenchmarkEntry,
    get_action_space,
    get_observation_dim,
)
from process_control_benchmarks.bsm1.environment import BSM1Environment
from process_control_benchmarks.registry import BENCHMARK_REGISTRY as BOUND_BENCHMARK_REGISTRY
from process_control_benchmarks.registry import create_environment


def _make_benchmark(entry: BenchmarkEntry):
    module = importlib.import_module(entry.module)
    config = getattr(module, entry.config_cls)()
    return getattr(module, entry.make_fn)(config), config


def _mid_range_action(entry: BenchmarkEntry, config: object):
    space = get_action_space(entry, config)
    return (space.low + space.high) / 2


@pytest.mark.parametrize("entry", BENCHMARK_REGISTRY, ids=lambda entry: entry.name)
def test_registry_resets_are_jit_traceable(entry: BenchmarkEntry):
    """Every registered reset compiles, returns its declared observation, and batches."""
    with jax.enable_x64(entry.requires_x64):
        (reset, _), _config = _make_benchmark(entry)
        keys = jax.random.split(jax.random.PRNGKey(0), 2)

        state, obs = jax.jit(reset)(keys[0])
        batched_states, batched_obs = jax.vmap(reset)(keys)

        obs_dim = get_observation_dim(reset)

    assert obs.shape == (obs_dim,)
    assert batched_obs.shape == (2, obs_dim)
    assert jax.tree.leaves(state)
    assert jax.tree.leaves(batched_states)


@pytest.mark.parametrize("entry", BENCHMARK_REGISTRY, ids=lambda entry: entry.name)
def test_registry_entries_declare_action_bounds(entry: BenchmarkEntry) -> None:
    """Every registered benchmark exposes finite action bounds, one pair per action."""
    module = importlib.import_module(entry.module)
    config = getattr(module, entry.config_cls)()
    action_space = get_action_space(entry, config)

    assert len(action_space.actions) > 0
    assert action_space.low.shape == (len(action_space.actions),)
    assert action_space.high.shape == (len(action_space.actions),)
    assert jnp.all(action_space.low < action_space.high)


@pytest.mark.parametrize("entry", BENCHMARK_REGISTRY, ids=lambda entry: entry.name)
def test_registry_rollouts_stay_finite(entry: BenchmarkEntry):
    """Every registered benchmark stays finite during a compiled short rollout."""
    with jax.enable_x64(entry.requires_x64):
        _assert_rollout_finite(entry)


def _assert_rollout_finite(entry: BenchmarkEntry) -> None:
    (reset, step), config = _make_benchmark(entry)
    action = _mid_range_action(entry, config)
    state, _ = reset(jax.random.PRNGKey(1))

    def scan_step(carry: tuple[object, jax.Array], step_index: jax.Array):
        current_state, key = carry
        next_key = jax.random.fold_in(key, step_index)
        next_state, obs, reward, _done, _info = step(current_state, action, next_key)
        return (next_state, key), (obs, reward)

    def rollout(s: object):
        return jax.lax.scan(scan_step, (s, jax.random.PRNGKey(2)), jnp.arange(200))

    (_, _), (obs, reward) = jax.jit(rollout)(state)

    assert obs.shape == (200, get_observation_dim(reset))
    assert jnp.all(jnp.isfinite(obs))
    assert jnp.all(jnp.isfinite(reward))


@pytest.mark.parametrize("name", ["bsm1"])
def test_selected_registry_resets_report_initial_observation(name: str) -> None:
    """Selected benchmark resets expose their initialized observation."""
    entry = next(item for item in BOUND_BENCHMARK_REGISTRY if item.name == name)
    with jax.enable_x64(entry.requires_x64):
        environment = create_environment(entry, {})
        assert isinstance(environment, BSM1Environment)
        obs, _state = environment.reset(jax.random.PRNGKey(3), environment.default_params())

    assert jnp.any(obs != 0.0)


def test_h2s_registry_has_one_bound_owner() -> None:
    """Give the H2S public name a single bound owner.

    The legacy registry must not retain a second implementation.
    """
    assert all(entry.name != "h2s_scrubber" for entry in BENCHMARK_REGISTRY)
    h2s_entries = tuple(entry for entry in BOUND_BENCHMARK_REGISTRY if entry.name == "h2s_scrubber")

    assert len(h2s_entries) == 1
    assert h2s_entries[0].module == "process_control_benchmarks.h2s_scrubber.environment"
