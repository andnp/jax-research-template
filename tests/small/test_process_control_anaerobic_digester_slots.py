from process_control.benchmarks.anaerobic_digester import AnaerobicDigesterConfig, make_anaerobic_digester_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_anaerobic_digester_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_anaerobic_digester_benchmark(AnaerobicDigesterConfig())
    assert_legacy_trace("anaerobic_digester", reset, step)
