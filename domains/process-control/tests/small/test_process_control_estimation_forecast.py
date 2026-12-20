"""Contracts for forecasting a bound model from recorded history."""

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.estimation.forecast import forecast_from_history
from process_control.model import BoundModel
from process_control.sysid.fidelity import align_predictions
from process_control.sysid.runner import BoundReplayArrays, replay_bound_model
from process_control.sysid.trace import SamplingKind, UniformTrace

TOTAL = 8
HISTORY = 5
OFFSET = 0.5
KEY = jax.random.key(0)
Series = Callable[[int], tuple[dict[str, Any], dict[str, jax.Array]]]
TraceFactory = Callable[..., UniformTrace]


def _rows(tree: Mapping[str, Any], start: int, stop: int) -> dict[str, Any]:
    def take(value: Any) -> Any:
        return value[start:stop]

    return jax.tree.map(take, dict(tree))


def _straight_arrays(
    model: BoundModel, series: Series, trace_factory: TraceFactory, sampling: SamplingKind
) -> BoundReplayArrays:
    """The whole run replayed as one trace: the reference for any history-then-future forecast."""
    exogenous, actions = series(TOTAL)
    trace = trace_factory(TOTAL, exogenous, actions, sampling_kind=sampling)
    return replay_bound_model(model, model.default_params(), trace, KEY).arrays


def _aligned_future(arrays: BoundReplayArrays, sampling: SamplingKind) -> np.ndarray:
    """Future rows of the straight replay, aligned as the historian samples them."""
    predicted = arrays.predicted_sensors["level"]
    if sampling is SamplingKind.BUCKET:
        aligned, _ = align_predictions(
            predicted, sampling, arrays.initial_sensors["level"], arrays.status.substep_sensors["level"]
        )
    else:
        aligned, _ = align_predictions(predicted, sampling)
    return np.asarray(aligned)[HISTORY:]


def test_without_bias_window_the_forecast_equals_the_aligned_straight_replay(
    tank_model: BoundModel, tank_series: Series, tank_trace: TraceFactory
) -> None:
    """Continue the history's state open loop, keying future rows as the full run would."""
    model = tank_model
    exogenous, actions = tank_series(TOTAL)
    history = tank_trace(HISTORY, _rows(exogenous, 0, HISTORY), _rows(actions, 0, HISTORY))

    result = forecast_from_history(
        model,
        model.default_params(),
        KEY,
        history,
        _rows(exogenous, HISTORY, TOTAL),
        _rows(actions, HISTORY, TOTAL),
        bias_window=None,
    )

    assert result.sensors == ("level",)
    assert result.bias is None
    np.testing.assert_allclose(np.asarray(result.corrected), np.asarray(result.predicted))
    expected = _aligned_future(_straight_arrays(model, tank_series, tank_trace, SamplingKind.POINT), SamplingKind.POINT)
    np.testing.assert_allclose(np.asarray(result.predicted)[:, 0], expected, atol=1e-6)


def test_bucket_sensor_forecast_matches_the_aligned_straight_replay(
    tank_model: BoundModel, tank_series: Series, tank_trace: TraceFactory
) -> None:
    """Align bucket-mean future rows to the history's last boundary, as the historian's bucket means are."""
    model = tank_model
    exogenous, actions = tank_series(TOTAL)
    history = tank_trace(
        HISTORY,
        _rows(exogenous, 0, HISTORY),
        _rows(actions, 0, HISTORY),
        sampling_kind=SamplingKind.BUCKET,
    )

    result = forecast_from_history(
        model,
        model.default_params(),
        KEY,
        history,
        _rows(exogenous, HISTORY, TOTAL),
        _rows(actions, HISTORY, TOTAL),
        bias_window=None,
    )

    expected = _aligned_future(_straight_arrays(model, tank_series, tank_trace, SamplingKind.BUCKET), SamplingKind.BUCKET)
    np.testing.assert_allclose(np.asarray(result.predicted)[:, 0], expected, atol=1e-6)


def test_bias_correction_removes_a_constant_sensor_offset(
    tank_model: BoundModel, tank_series: Series, tank_trace: TraceFactory
) -> None:
    """Recover a constant plant-to-model offset from history and apply it to the open-loop forecast."""
    model = tank_model
    exogenous, actions = tank_series(TOTAL)
    straight = _straight_arrays(model, tank_series, tank_trace, SamplingKind.POINT)
    raw = np.asarray(straight.predicted_sensors["level"])
    # Point samples at row i record the prediction from interval i-1, plus the plant's constant offset.
    recorded = jnp.concatenate((jnp.zeros(1), jnp.asarray(raw[: HISTORY - 1]))) + OFFSET
    history = tank_trace(HISTORY, _rows(exogenous, 0, HISTORY), _rows(actions, 0, HISTORY), level=recorded)

    result = forecast_from_history(
        model,
        model.default_params(),
        KEY,
        history,
        _rows(exogenous, HISTORY, TOTAL),
        _rows(actions, HISTORY, TOTAL),
        bias_window=3,
    )

    assert result.bias is not None
    np.testing.assert_allclose(np.asarray(result.bias), [OFFSET], atol=1e-5)
    expected = _aligned_future(straight, SamplingKind.POINT) + OFFSET
    np.testing.assert_allclose(np.asarray(result.corrected)[:, 0], expected, atol=1e-5)


def test_repeated_forecasts_do_not_retrace_the_model(
    counting_tank: tuple[BoundModel, list[int]], tank_series: Series, tank_trace: TraceFactory
) -> None:
    """Reuse the compiled replay and continuation for repeated forecasts of the same shapes."""
    model, traced = counting_tank
    params = model.default_params()
    exogenous, actions = tank_series(TOTAL)
    history = tank_trace(HISTORY, _rows(exogenous, 0, HISTORY), _rows(actions, 0, HISTORY))
    future = (_rows(exogenous, HISTORY, TOTAL), _rows(actions, HISTORY, TOTAL))

    forecast_from_history(model, params, KEY, history, *future, bias_window=2)
    traces_after_first = len(traced)
    forecast_from_history(model, params, KEY, history, *future, bias_window=2)

    assert traces_after_first > 0
    assert len(traced) == traces_after_first


def test_forecast_needs_at_least_one_future_row(
    tank_model: BoundModel, tank_series: Series, tank_trace: TraceFactory
) -> None:
    """Reject an empty future instead of returning an empty forecast."""
    model = tank_model
    exogenous, actions = tank_series(TOTAL)
    history = tank_trace(HISTORY, _rows(exogenous, 0, HISTORY), _rows(actions, 0, HISTORY))
    empty_exogenous, empty_actions = tank_series(0)

    with pytest.raises(ValueError, match="at least one future row"):
        forecast_from_history(
            model,
            model.default_params(),
            KEY,
            history,
            empty_exogenous,
            empty_actions,
            bias_window=None,
        )
