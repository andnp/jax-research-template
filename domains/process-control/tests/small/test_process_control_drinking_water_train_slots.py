from collections.abc import Callable

import jax
from process_control.benchmarks.drinking_water_train import DrinkingWaterTrainConfig, make_drinking_water_train_benchmark


def test_drinking_water_train_matches_pre_slot_output(
    assert_legacy_trace: Callable[..., list[dict[str, jax.Array]]],
) -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_drinking_water_train_benchmark(DrinkingWaterTrainConfig())
    assert_legacy_trace("drinking_water_train", reset, step)
