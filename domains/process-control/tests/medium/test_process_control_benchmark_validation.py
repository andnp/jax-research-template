"""Numeric reset and one-step checks for synthetic registered benchmarks."""

import jax
import numpy as np
import pytest
from process_control_benchmarks.environment import Environment
from process_control_benchmarks.registry import (
    BENCHMARK_REGISTRY,
    BenchmarkEntry,
    ProvenanceKind,
    create_environment,
)

SYNTHETIC_BENCHMARKS = tuple(
    entry for entry in BENCHMARK_REGISTRY if entry.provenance.kind == ProvenanceKind.SYNTHETIC
)


@pytest.mark.parametrize(
    "entry",
    SYNTHETIC_BENCHMARKS,
    ids=lambda entry: entry.name,
)
def test_synthetic_reset_and_step_remain_inside_declared_physical_envelope(entry: BenchmarkEntry) -> None:
    """A normal mid-range action returns finite observations inside declared bounds."""
    with jax.enable_x64(entry.requires_x64):
        environment = create_environment(entry, {})
        assert isinstance(environment, Environment)
        params = environment.default_params()
        observation, state = environment.reset(jax.random.PRNGKey(0), params)
        action_space = environment.action_space
        action = (action_space.low + action_space.high) / 2
        next_observation, _, _, _, info = environment.step(jax.random.PRNGKey(1), state, action, params)

    bounds = environment.observation_space
    for values in (observation, next_observation):
        assert np.all(np.isfinite(values)), entry.name
        assert np.all(values >= bounds.low), entry.name
        assert np.all(values <= bounds.high), entry.name
    assert int(info["integration_status"]) == 0, entry.name


@pytest.mark.skip(reason="M6 must supply historian spans and fixed Rule 1 tolerances")
def test_h2s_matches_historian_rule_one() -> None:
    """M6 owns the historian-backed Rule 1 validation boundary for identified H2S.

    The placeholder must remain skipped until M6 supplies spans and Rule 1 tolerances.
    """
