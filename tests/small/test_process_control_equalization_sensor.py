"""Time-based level analyzer configuration for the equalization benchmark."""

import math

import pytest
from process_control.benchmarks.equalization_tank import EqualizationTankBenchmarkConfig


def test_level_t90_preserves_the_old_step_response() -> None:
    """The level T90 preserves its former one-step coefficient."""
    config = EqualizationTankBenchmarkConfig()
    assert math.exp(-config.dt * math.log(10.0) / config.level_t90) == pytest.approx(0.1)
