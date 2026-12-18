"""Contracts for generic system-identification scorecard metrics."""

import numpy as np
from process_control.sysid.scorecard import (
    cost_log_ratio,
    dynamics_response_curve,
    loop_statistics,
    setpoint_move_response,
)


def test_setpoint_move_response_averages_valid_transitions() -> None:
    """Measure the signed response after moves with complete before and after windows."""
    result = setpoint_move_response(
        np.array([0, 0, 1, 1, 2, 2], dtype=float),
        np.array([0, 0, 1, 2, 3, 4], dtype=float),
        np.ones(6, dtype=bool),
        0.5,
        2,
        2,
        "dimensionless",
    )
    assert result.valid_count == 2
    assert result.value == 1.75


def test_cost_and_loop_metrics_preserve_their_declared_denominators() -> None:
    """Use only positive paired costs and measured loop rows in each summary."""
    cost = cost_log_ratio(np.array([2.0, 0.0]), np.array([4.0, 1.0]), np.ones(2, dtype=bool))
    error, automatic = loop_statistics(
        np.array([1.0, 4.0]),
        np.array([0.0, 2.0]),
        np.array([True, False]),
        np.ones(2, dtype=bool),
        "dimensionless",
    )
    assert np.isclose(cost.value, np.log(2.0))
    assert cost.valid_count == 1
    assert error.value == 1.5
    assert automatic.value == 0.5


def test_dynamics_curve_aligns_response_offsets() -> None:
    """Pool valid response samples by their distance from each detected move."""
    curve = dynamics_response_curve(
        np.array([1.0, 2.0, 3.0, 4.0]),
        (0, 2),
        2,
        np.ones(4, dtype=bool),
        "dimensionless",
    )
    assert [item.value for item in curve] == [2.0, 3.0]
    assert [item.valid_count for item in curve] == [2, 2]
