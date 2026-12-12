from collections.abc import Callable

import jax
from process_control.benchmarks.membrane_fouling import MembraneFoulingConfig, make_membrane_fouling_benchmark


def test_membrane_fouling_matches_pre_slot_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_membrane_fouling_benchmark(MembraneFoulingConfig())
    assert_legacy_trace("membrane_fouling", reset, step)
