from collections.abc import Callable

import jax
from process_control.benchmarks.ph_neutralization import PhNeutralizationBenchmarkConfig, make_ph_neutralization_benchmark


def test_ph_neutralization_matches_pre_slot_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_ph_neutralization_benchmark(PhNeutralizationBenchmarkConfig())
    assert_legacy_trace("ph_neutralization", reset, step)
