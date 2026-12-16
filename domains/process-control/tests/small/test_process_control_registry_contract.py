import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.bsm1.environment import BSM1Environment
from process_control_benchmarks.registry import BENCHMARK_REGISTRY as BOUND_BENCHMARK_REGISTRY
from process_control_benchmarks.registry import create_environment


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
    """Give the H2S public name a single bound owner."""
    h2s_entries = tuple(entry for entry in BOUND_BENCHMARK_REGISTRY if entry.name == "h2s_scrubber")

    assert len(h2s_entries) == 1
    assert h2s_entries[0].module == "process_control_benchmarks.h2s_scrubber.environment"
