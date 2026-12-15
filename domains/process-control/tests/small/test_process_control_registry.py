from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.benchmarks.bsm1_avn import BSM1AvNBenchmarkConfig
from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig
from process_control.benchmarks.registry import get_action_bounds, get_action_dim, get_benchmark_entry


def test_get_benchmark_entry_returns_known_metadata() -> None:
    entry = get_benchmark_entry("bsm1_avn")

    assert entry.name == "bsm1_avn"
    assert entry.module == "process_control.benchmarks.bsm1_avn"


def test_get_benchmark_entry_reports_available_names() -> None:
    with pytest.raises(ValueError, match="Unknown benchmark 'missing'") as error:
        get_benchmark_entry("missing")

    assert "bsm1_avn" in str(error.value)
    with pytest.raises(ValueError, match="Unknown benchmark 'bsm1'"):
        get_benchmark_entry("bsm1")


def test_get_action_bounds_reads_vector_configured_values() -> None:
    """Return configured vector action bounds for the H2S benchmark."""
    entry = get_benchmark_entry("h2s_scrubber")
    config = H2SScrubberConfig(
        caustic=replace(H2SScrubberConfig.caustic, setpoint=replace(H2SScrubberConfig.caustic.setpoint, low=8.5, high=10.5)),
        bleach=replace(H2SScrubberConfig.bleach, setpoint=replace(H2SScrubberConfig.bleach.setpoint, low=450.0, high=750.0)),
        makeup=replace(H2SScrubberConfig.makeup, setpoint=replace(H2SScrubberConfig.makeup.setpoint, low=12.0, high=28.0)),
    )

    low, high = get_action_bounds(entry, config)
    assert jnp.array_equal(low, jnp.array([8.5, 450.0, 12.0]))
    assert jnp.array_equal(high, jnp.array([10.5, 750.0, 28.0]))


def test_bsm1_avn_registers_its_three_physical_actions() -> None:
    """
    The AvN benchmark exposes DO setpoint, aerated fraction and carbon flow with x64 enabled.
    """
    entry = get_benchmark_entry("bsm1_avn")

    assert entry.requires_x64
    assert get_action_dim(entry, BSM1AvNBenchmarkConfig()) == 3
    low, high = get_action_bounds(entry, BSM1AvNBenchmarkConfig())
    assert jnp.array_equal(low, jnp.array([0.3, 0.3, 0.0]))
    assert jnp.array_equal(high, jnp.array([3.0, 1.0, 5.0 / 24.0]))


