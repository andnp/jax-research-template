"""Time-based ammonia analyzer configuration for reject-water control."""

import math

import pytest
from process_control.benchmarks.reject_water import RejectWaterConfig


def test_nh4_t90_preserves_the_old_sampled_response() -> None:
    """The NH4 T90 preserves its former six-step sample coefficient."""
    config = RejectWaterConfig()
    assert math.exp(-config.nh4_sample_interval * math.log(10.0) / config.nh4_t90) == pytest.approx(0.7)
