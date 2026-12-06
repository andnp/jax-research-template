from process_control.benchmarks.drinking_water_train import DrinkingWaterTrainConfig, make_drinking_water_train_benchmark

from tests.small.control_slot_legacy_trace import assert_legacy_trace


def test_drinking_water_train_matches_pre_slot_output() -> None:
    """Compare a 24-step, bound-spanning trace captured via git archive from pre-migration source."""
    reset, step = make_drinking_water_train_benchmark(DrinkingWaterTrainConfig())
    assert_legacy_trace("drinking_water_train", reset, step)
