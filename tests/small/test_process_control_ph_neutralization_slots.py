from process_control.benchmarks.ph_neutralization import PhNeutralizationBenchmarkConfig, make_ph_neutralization_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_ph_neutralization_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_ph_neutralization_benchmark(PhNeutralizationBenchmarkConfig())
    assert_legacy_trace("ph_neutralization", reset, step)
