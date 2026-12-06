from process_control.benchmarks.membrane_fouling import MembraneFoulingConfig, make_membrane_fouling_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_membrane_fouling_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_membrane_fouling_benchmark(MembraneFoulingConfig())
    assert_legacy_trace("membrane_fouling", reset, step)
