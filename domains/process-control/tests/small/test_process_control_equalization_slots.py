from collections.abc import Callable

import jax
from process_control.benchmarks.equalization_tank import EqualizationTankBenchmarkConfig, make_equalization_tank_benchmark


def test_equalization_tank_agent_drive_matches_pre_slot_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_equalization_tank_benchmark(EqualizationTankBenchmarkConfig())
    info_trace = assert_legacy_trace("equalization_tank", reset, step, frozenset({"pi_outlet"}))
    assert all("pi_outlet" not in info for info in info_trace)
