from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.benchmarks.bsm1 import BSM1Config, bsm1_recycle_control
from process_control.benchmarks.bsm1_avn import BSM1AvNBenchmarkConfig
from process_control.benchmarks.chlorine import ChlorineBenchmarkConfig, supervisory_dosing
from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig
from process_control.benchmarks.registry import get_action_bounds, get_action_dim, get_action_space, get_benchmark_entry
from process_control.control_slots.sources import Open


def test_get_benchmark_entry_returns_known_metadata() -> None:
    entry = get_benchmark_entry("chlorine")

    assert entry.name == "chlorine"
    assert entry.module == "process_control.benchmarks.chlorine"
    assert get_action_dim(entry, ChlorineBenchmarkConfig()) == 1


def test_get_benchmark_entry_reports_available_names() -> None:
    with pytest.raises(ValueError, match="Unknown benchmark 'missing'") as error:
        get_benchmark_entry("missing")

    assert "chlorine" in str(error.value)
    assert "bsm1" in str(error.value)


def test_get_action_bounds_reads_scalar_configured_values() -> None:
    """Return configured scalar action bounds for a direct chlorine benchmark."""
    entry = get_benchmark_entry("chlorine")
    config = ChlorineBenchmarkConfig(pump_min_dose=1.0, pump_max_dose=10.0)

    low, high = get_action_bounds(entry, config)
    assert jnp.array_equal(low, jnp.array([1.0]))
    assert jnp.array_equal(high, jnp.array([10.0]))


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


def test_bsm1_action_space_follows_its_handle_configuration() -> None:
    """BSM1 bounds and dimension come from its handles, so a preset with other agent handles changes both."""
    entry = get_benchmark_entry("bsm1")
    recycle = bsm1_recycle_control()

    assert entry.requires_x64
    assert get_action_dim(entry, BSM1Config()) == 3
    assert get_action_dim(entry, recycle) == 2
    low, high = get_action_bounds(entry, recycle)
    assert jnp.array_equal(low, jnp.array([0.0, 0.0]))
    assert jnp.array_equal(high, jnp.array([92230.0 / 24.0, 36892.0 / 24.0]))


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


def test_get_action_bounds_keeps_chlorine_pump_bounds_for_each_drive() -> None:
    """Keep the existing chlorine registry bounds while drives move into control slots."""
    entry = get_benchmark_entry("chlorine")
    base = ChlorineBenchmarkConfig()
    config = ChlorineBenchmarkConfig(dosing=supervisory_dosing(base, Open("residual_setpoint", 0.0, 8.0)))

    space = get_action_space(entry, config)
    assert jnp.array_equal(space.low, jnp.array([0.0]))
    assert jnp.array_equal(space.high, jnp.array([8.0]))
