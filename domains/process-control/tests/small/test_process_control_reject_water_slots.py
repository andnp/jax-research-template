from collections.abc import Callable

import jax
from process_control.benchmarks.reject_water import RejectWaterConfig, make_reject_water_benchmark


def test_reject_water_matches_pre_slot_output(assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]]) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_reject_water_benchmark(RejectWaterConfig())
    assert_legacy_trace("reject_water", reset, step)
