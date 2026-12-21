"""Contracts for sweeping calibrated coordinates to their bounds one at a time."""

import jax.numpy as jnp
from process_control.sysid.bound_sensitivity import bound_sensitivity
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace

PARAMS = {"a": jnp.array(1.0), "b": jnp.array(2.0), "c": jnp.array(9.0)}
SPACE = ParameterSpace(
    (
        ParameterCoordinate("a", "['a']", 0.0, 4.0),
        ParameterCoordinate("b", "['b']", -1.0, 3.0),
    ),
    PARAMS,
)


def _linear_vector(params: dict[str, jnp.ndarray]) -> jnp.ndarray:
    return jnp.stack([3.0 * params["a"] + params["b"], params["c"]])


def _linear_scalar(params: dict[str, jnp.ndarray]) -> jnp.ndarray:
    return 3.0 * params["a"] + params["b"]


class TestBoundSensitivity:
    def test_vector_metric_gives_one_row_per_coordinate_and_bound(self) -> None:
        """Shape the result as (coordinates, lower and upper bound, metric shape)."""
        result = bound_sensitivity(SPACE, PARAMS, SPACE.encode(PARAMS), _linear_vector)
        assert result.shape == (2, 2, 2)

    def test_each_entry_moves_one_coordinate_and_holds_the_others(self) -> None:
        """Evaluate the metric at each bound with all other coordinates held at values."""
        values = jnp.array([3.0, 0.0])
        result = bound_sensitivity(SPACE, PARAMS, values, _linear_vector)
        expected = jnp.array(
            [
                [[0.0, 9.0], [12.0, 9.0]],
                [[8.0, 9.0], [12.0, 9.0]],
            ]
        )
        assert jnp.allclose(result, expected)

    def test_scalar_metric_gives_coordinates_by_bounds(self) -> None:
        """Drop the metric axis for a scalar metric, leaving a (coordinates, 2) array."""
        values = jnp.array([3.0, 0.0])
        result = bound_sensitivity(SPACE, PARAMS, values, _linear_scalar)
        assert result.shape == (2, 2)
        assert jnp.allclose(result, jnp.array([[0.0, 12.0], [8.0, 12.0]]))
