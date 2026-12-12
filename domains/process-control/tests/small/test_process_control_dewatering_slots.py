from collections.abc import Callable

import jax
from process_control.benchmarks.dewatering import DewateringConfig, make_dewatering_benchmark


def test_dewatering_matches_pre_slot_output(assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]]) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_dewatering_benchmark(DewateringConfig())
    assert_legacy_trace("dewatering", reset, step)
