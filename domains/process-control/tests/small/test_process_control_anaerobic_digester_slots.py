from collections.abc import Callable

import jax
from process_control.benchmarks.anaerobic_digester import AnaerobicDigesterConfig, make_anaerobic_digester_benchmark


def test_anaerobic_digester_matches_pre_slot_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_anaerobic_digester_benchmark(AnaerobicDigesterConfig())
    assert_legacy_trace("anaerobic_digester", reset, step)
