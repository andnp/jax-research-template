from process_control.benchmarks.dewatering import DewateringConfig, make_dewatering_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_dewatering_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_dewatering_benchmark(DewateringConfig())
    assert_legacy_trace("dewatering", reset, step)
