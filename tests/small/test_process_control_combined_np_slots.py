from process_control.benchmarks.combined_np import CombinedNPConfig, make_combined_np_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_combined_np_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_combined_np_benchmark(CombinedNPConfig())
    assert_legacy_trace("combined_np", reset, step)
