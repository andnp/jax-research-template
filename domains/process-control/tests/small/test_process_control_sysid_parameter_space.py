"""Contracts for mapping calibration coordinates into Params pytrees."""

import jax
import jax.numpy as jnp
import pytest
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace


def test_parameter_space_round_trips_selected_params_leaves() -> None:
    """Replace one selected node parameter while preserving the rest of Params."""
    params = Params(nodes={"n": {"gain": jnp.array(2.0), "fixed": jnp.array(7.0)}}, instruments={})
    space = ParameterSpace((ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0),), params)

    encoded = space.encode(params)
    decoded = space.decode(params, jnp.array([3.0]))
    decoded_node = decoded.nodes["n"]
    assert isinstance(decoded_node, dict)
    gain = decoded_node["gain"]
    fixed = decoded_node["fixed"]
    assert isinstance(gain, jax.Array)
    assert isinstance(fixed, jax.Array)

    assert jnp.array_equal(encoded, jnp.array([2.0]))
    assert gain == 3.0
    assert fixed == 7.0


def test_parameter_space_rejects_unknown_paths_with_nearest_valid_path() -> None:
    """Reject a mistyped coordinate during construction.

    The error should suggest the closest valid Params leaf.
    """
    params = Params(nodes={"n": {"gain": jnp.array(2.0)}}, instruments={})

    with pytest.raises(ValueError) as error:
        ParameterSpace((ParameterCoordinate("gain", ".nodes['n']['gaim']", 0.0, 4.0),), params)

    assert ".nodes['n']['gaim']" in str(error.value)
    assert ".nodes['n']['gain']" in str(error.value)


def _two_leaf_params() -> Params:
    return Params(
        nodes={"n": {"alpha": jnp.array(1.0), "beta": jnp.array(5.0), "fixed": jnp.array(9.0)}},
        instruments={},
    )


def _node_leaf(params: Params, name: str) -> jax.Array:
    node = params.nodes["n"]
    assert isinstance(node, dict)
    leaf = node[name]
    assert isinstance(leaf, jax.Array)
    return leaf


def test_parameter_space_orders_vectors_and_bounds_by_coordinate_not_params_order() -> None:
    """Follow the declared coordinate order for encode, decode and bounds arrays."""
    params = _two_leaf_params()
    space = ParameterSpace(
        (
            ParameterCoordinate("beta", ".nodes['n']['beta']", 2.0, 8.0),
            ParameterCoordinate("alpha", ".nodes['n']['alpha']", -1.0, 3.0),
        ),
        params,
    )

    lower, upper = space.bounds

    assert jnp.array_equal(space.encode(params), jnp.array([5.0, 1.0]))
    assert jnp.array_equal(lower, jnp.array([2.0, -1.0]))
    assert jnp.array_equal(upper, jnp.array([8.0, 3.0]))

    decoded = space.decode(params, jnp.array([6.0, 2.0]))
    assert _node_leaf(decoded, "alpha") == 2.0
    assert _node_leaf(decoded, "beta") == 6.0
    assert _node_leaf(decoded, "fixed") == 9.0


def test_parameter_space_decode_keeps_leaf_dtype_and_rejects_wrong_width() -> None:
    """Preserve each replaced leaf's dtype and refuse vectors that misalign coordinates."""
    params = Params(nodes={"n": {"gain": jnp.array(2.0, dtype=jnp.float32)}}, instruments={})
    space = ParameterSpace((ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0),), params)

    decoded = space.decode(params, jnp.array([3], dtype=jnp.int32))
    assert _node_leaf(decoded, "gain").dtype == jnp.float32

    with pytest.raises(ValueError, match="must match the coordinate count"):
        space.decode(params, jnp.array([1.0, 2.0]))


def test_parameter_space_rejects_non_scalar_leaves_and_duplicate_coordinates() -> None:
    """Refuse coordinates that select arrays or repeat a name or path."""
    params = Params(nodes={"n": {"vector": jnp.zeros(2), "gain": jnp.array(1.0)}}, instruments={})

    with pytest.raises(ValueError, match="scalar Params leaves"):
        ParameterSpace((ParameterCoordinate("vector", ".nodes['n']['vector']", 0.0, 1.0),), params).encode(params)

    gain = ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0)
    with pytest.raises(ValueError, match="must be non-empty and unique"):
        ParameterSpace((gain, gain), params)
