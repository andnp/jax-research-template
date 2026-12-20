"""Contracts for per-sensor output bias from recent observed-minus-predicted rows."""

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from process_control.estimation.output_bias import OutputBias, output_bias


def test_constant_offset_is_recovered_exactly() -> None:
    """Report each sensor's constant gap between observation and prediction."""
    predicted = jnp.arange(12.0).reshape(6, 2)
    observed = predicted + jnp.array([0.5, -2.0])

    result = output_bias(observed, predicted, jnp.ones((6, 2), dtype=bool), window=4)

    assert jnp.array_equal(result.bias, jnp.array([0.5, -2.0]))
    assert jnp.array_equal(result.count, jnp.array([4, 4]))


def test_only_the_last_window_valid_rows_are_averaged() -> None:
    """Ignore gaps older than the window."""
    predicted = jnp.zeros((5, 1))
    observed = jnp.array([[1.0], [1.0], [1.0], [10.0], [10.0]])

    result = output_bias(observed, predicted, jnp.ones((5, 1), dtype=bool), window=2)

    assert jnp.array_equal(result.bias, jnp.array([10.0]))
    assert jnp.array_equal(result.count, jnp.array([2]))


def test_invalid_rows_are_skipped_when_selecting_the_window() -> None:
    """Count the last valid rows, not the last rows of the history."""
    predicted = jnp.zeros((5, 1))
    observed = jnp.array([[1.0], [1.0], [1.0], [10.0], [10.0]])
    valid = jnp.array([[True], [True], [True], [False], [False]])

    result = output_bias(observed, predicted, valid, window=2)

    assert jnp.array_equal(result.bias, jnp.array([1.0]))
    assert jnp.array_equal(result.count, jnp.array([2]))


def test_sensor_without_valid_rows_gets_zero_bias_and_count() -> None:
    """Report an all-invalid sensor as absent rather than raising or returning NaN."""
    predicted = jnp.zeros((3, 2))
    observed = jnp.array([[1.0, 7.0], [2.0, 8.0], [3.0, 9.0]])
    valid = jnp.array([[True, False], [True, False], [True, False]])

    result = output_bias(observed, predicted, valid, window=3)

    assert jnp.array_equal(result.bias, jnp.array([2.0, 0.0]))
    assert jnp.array_equal(result.count, jnp.array([3, 0]))


def test_bias_is_computed_under_jit() -> None:
    """Keep the estimate usable inside compiled code, including the empty-sensor case."""
    predicted = jnp.zeros((4, 2))
    observed = jnp.array([[1.0, 5.0], [1.0, 5.0], [1.0, 5.0], [1.0, 5.0]])
    valid = jnp.array([[True, False]] * 4)

    @jax.jit
    def compiled(o: jax.Array, p: jax.Array, v: jax.Array) -> OutputBias:
        return output_bias(o, p, v, window=2)

    result = compiled(observed, predicted, valid)

    assert jnp.array_equal(result.bias, jnp.array([1.0, 0.0]))
    assert jnp.array_equal(result.count, jnp.array([2, 0]))


@pytest.mark.parametrize("window", [0, -1, 2.0])
def test_window_must_be_a_positive_integer(window: Any) -> None:
    """Reject windows that cannot select any row."""
    values = jnp.zeros((3, 1))
    with pytest.raises(ValueError, match="window must be an integer of at least 1 row"):
        output_bias(values, values, jnp.ones((3, 1), dtype=bool), window=window)


def test_shape_errors_name_the_array_to_fix() -> None:
    """Explain which argument has the wrong shape."""
    values = jnp.zeros((3, 2))
    with pytest.raises(ValueError, match="predicted must match observed shape"):
        output_bias(values, jnp.zeros((3, 1)), jnp.ones((3, 2), dtype=bool), window=1)
    with pytest.raises(ValueError, match="valid must match observed shape"):
        output_bias(values, values, jnp.ones((3,), dtype=bool), window=1)
    with pytest.raises(ValueError, match="observed must have shape"):
        output_bias(jnp.zeros((3,)), jnp.zeros((3,)), jnp.ones((3,), dtype=bool), window=1)
