from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig
from process_control.benchmarks.registry import get_action_bounds
from process_control.benchmarks.registry import get_benchmark_entry as get_legacy_entry
from process_control_benchmarks.registry import (
    ProvenanceKind,
    get_benchmark_entry,
)


def test_bsm1_avn_is_owned_by_the_migrated_registry() -> None:
    """The AvN public name belongs to the bound registry.

    The old registry must reject the same name after the ownership transfer.
    """
    entry = get_benchmark_entry("bsm1_avn")

    assert entry.module == "process_control_benchmarks.bsm1_avn.environment"
    assert entry.config_cls == "BSM1AvNConfig"
    assert entry.factory == "make_bsm1_avn_environment"
    assert entry.requires_x64
    assert entry.provenance.kind == ProvenanceKind.PUBLISHED_REFERENCE_PLANT

    with pytest.raises(ValueError, match="Unknown benchmark 'bsm1_avn'"):
        get_legacy_entry("bsm1_avn")


def test_legacy_registry_keeps_only_legacy_benchmarks() -> None:
    """Legacy lookup does not claim migrated benchmarks.

    BSM1 was already moved before the AvN registry switch.
    """
    with pytest.raises(ValueError, match="Unknown benchmark 'bsm1'"):
        get_legacy_entry("bsm1")


def test_legacy_h2s_registry_keeps_configured_action_bounds() -> None:
    """The AvN switch leaves the H2S legacy entry's configured bounds intact.

    H2S remains owned by the legacy registry until its own switch lands.
    """
    entry = get_legacy_entry("h2s_scrubber")
    config = H2SScrubberConfig(
        caustic=replace(
            H2SScrubberConfig.caustic,
            setpoint=replace(H2SScrubberConfig.caustic.setpoint, low=8.5, high=10.5),
        ),
        bleach=replace(
            H2SScrubberConfig.bleach,
            setpoint=replace(H2SScrubberConfig.bleach.setpoint, low=450.0, high=750.0),
        ),
        makeup=replace(
            H2SScrubberConfig.makeup,
            setpoint=replace(H2SScrubberConfig.makeup.setpoint, low=12.0, high=28.0),
        ),
    )

    low, high = get_action_bounds(entry, config)

    assert jnp.array_equal(low, jnp.array([8.5, 450.0, 12.0]))
    assert jnp.array_equal(high, jnp.array([10.5, 750.0, 28.0]))
