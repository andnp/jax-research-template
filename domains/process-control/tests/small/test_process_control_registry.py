import jax.numpy as jnp
from process_control_benchmarks.h2s_scrubber.environment import H2SScrubberEnvironment
from process_control_benchmarks.registry import (
    ProvenanceKind,
    create_environment,
    get_benchmark_entry,
)


def test_bsm1_avn_is_owned_by_the_migrated_registry() -> None:
    """The AvN public name belongs to the bound registry."""
    entry = get_benchmark_entry("bsm1_avn")

    assert entry.module == "process_control_benchmarks.bsm1_avn.environment"
    assert entry.config_cls == "BSM1AvNConfig"
    assert entry.factory == "make_bsm1_avn_environment"
    assert entry.requires_x64
    assert entry.provenance.kind == ProvenanceKind.PUBLISHED_REFERENCE_PLANT


def test_h2s_registry_selects_identified_bound_environment() -> None:
    """Carry real-plant provenance through the migrated registry.

    The H2S public name must construct its bound environment.
    """
    entry = get_benchmark_entry("h2s_scrubber")
    environment = create_environment(entry, {})
    assert isinstance(environment, H2SScrubberEnvironment)

    assert entry.module == "process_control_benchmarks.h2s_scrubber.environment"
    assert entry.config_cls == "H2SScrubberConfig"
    assert entry.factory == "make_h2s_scrubber_environment"
    assert entry.provenance.kind is ProvenanceKind.IDENTIFIED_REAL_PLANT
    assert environment.action_space.shape == (3,)
    assert jnp.array_equal(environment.action_space.low, jnp.zeros((3,)))
    assert jnp.array_equal(environment.action_space.high, jnp.ones((3,)))
