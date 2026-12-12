from collections.abc import Callable

import jax
from process_control.benchmarks.combined_np import CombinedNPConfig, make_combined_np_benchmark


def test_combined_np_matches_pre_slot_output(assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]]) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_combined_np_benchmark(CombinedNPConfig())
    assert_legacy_trace("combined_np", reset, step)
