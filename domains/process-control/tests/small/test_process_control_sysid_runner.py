"""Contracts for repeated bound-model replays."""

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from process_control.model import BoundModel
from process_control.sysid.runner import replay_bound_model
from process_control.sysid.trace import UniformTrace

STEPS = 12


def test_repeated_replays_of_one_model_reuse_the_compiled_scan(
    counting_tank: tuple[BoundModel, list[int]],
    tank_series: Callable[[int], tuple[dict[str, Any], dict[str, jax.Array]]],
    tank_trace: Callable[..., UniformTrace],
) -> None:
    """Trace the model step once per model and input shape, not once per replay call."""
    model, traced = counting_tank
    params = model.default_params()
    exogenous, actions = tank_series(STEPS)
    trace = tank_trace(STEPS, exogenous, actions)
    key = jax.random.key(0)

    first = replay_bound_model(model, params, trace, key)
    traces_after_first = len(traced)
    second = replay_bound_model(model, params, trace, key)

    assert traces_after_first > 0
    assert len(traced) == traces_after_first
    assert np.array_equal(
        np.asarray(first.arrays.predicted_sensors["level"]),
        np.asarray(second.arrays.predicted_sensors["level"]),
    )
