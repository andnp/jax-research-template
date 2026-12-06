from process_control.benchmarks.equalization_tank import EqualizationTankBenchmarkConfig, make_equalization_tank_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_equalization_tank_agent_drive_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_equalization_tank_benchmark(EqualizationTankBenchmarkConfig())
    info_trace = assert_legacy_trace("equalization_tank", reset, step, frozenset({"pi_outlet"}))
    assert all("pi_outlet" not in info for info in info_trace)
