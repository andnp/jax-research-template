from process_control.benchmarks.reject_water import RejectWaterConfig, make_reject_water_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_reject_water_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_reject_water_benchmark(RejectWaterConfig())
    assert_legacy_trace("reject_water", reset, step)
