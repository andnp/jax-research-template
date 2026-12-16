"""Contracts for mapping calibration coordinates into Params pytrees."""

import jax
import jax.numpy as jnp
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace


def test_parameter_space_round_trips_selected_params_leaves() -> None:
    """Replace one selected node parameter while preserving the rest of Params."""
    params = Params(nodes={"n": {"gain": jnp.array(2.0), "fixed": jnp.array(7.0)}}, instruments={})
    space = ParameterSpace((ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0),))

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
