"""Contracts for mapping calibration coordinates into Params pytrees."""

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from process_control.model import Params
from process_control.sysid.frozen_fit import FrozenFit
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

    with pytest.raises(ValueError, match="scalar parameter leaves"):
        ParameterSpace((ParameterCoordinate("vector", ".nodes['n']['vector']", 0.0, 1.0),), params).encode(params)

    gain = ParameterCoordinate("gain", ".nodes['n']['gain']", 0.0, 4.0)
    with pytest.raises(ValueError, match="must be non-empty and unique"):
        ParameterSpace((gain, gain), params)


def _calibration_space() -> ParameterSpace:
    return ParameterSpace(
        (
            ParameterCoordinate("gain", "['gain']", 0.0, 4.0, scale=2.0, group="loop"),
            ParameterCoordinate("lag", "['lag']", 1.0, 8.0, group="process"),
        ),
        {"gain": 2.0, "lag": 3.0},
    )


def test_space_exposes_names_initial_values_bounds_and_scales_in_order() -> None:
    """Keep coordinate order aligned across the initial vector, bounds, scales and groups."""
    space = _calibration_space()

    assert space.names == ("gain", "lag")
    assert space.groups == ("loop", "process")
    assert jnp.array_equal(space.encode(space.template), jnp.array([2.0, 3.0]))
    assert jnp.array_equal(space.bounds[0], jnp.array([0.0, 1.0]))
    assert jnp.array_equal(space.bounds[1], jnp.array([4.0, 8.0]))
    assert jnp.array_equal(space.scales, jnp.array([2.0, 1.0]))


def test_parameter_space_digest_tracks_coordinate_identity_only() -> None:
    """Ignore search bounds while distinguishing coordinate paths and units."""
    coordinate = ParameterCoordinate("gain", "['gain']", 0.0, 4.0, unit="dimensionless")
    same_space = ParameterSpace((coordinate,), {"gain": 2.0})
    wider_bounds = ParameterSpace((ParameterCoordinate("gain", "['gain']", -1.0, 5.0, unit="dimensionless"),), {"gain": 2.0})
    changed_search_metadata = ParameterSpace(
        (ParameterCoordinate("gain", "['gain']", 0.0, 4.0, scale=50.0, group="retuned", unit="dimensionless", source="updated note"),),
        {"gain": 2.0},
    )
    renamed_path = ParameterSpace((ParameterCoordinate("gain", "['coefficient']", 0.0, 4.0, unit="dimensionless"),), {"coefficient": 2.0})
    changed_unit = ParameterSpace((ParameterCoordinate("gain", "['gain']", 0.0, 4.0, unit="m"),), {"gain": 2.0})

    assert same_space.digest == ParameterSpace((coordinate,), {"gain": 3.0}).digest
    assert same_space.digest == wider_bounds.digest
    assert same_space.digest == changed_search_metadata.digest
    assert same_space.digest != renamed_path.digest
    assert same_space.digest != changed_unit.digest


def test_space_selects_groups_without_reordering_coordinates() -> None:
    """Select staged-fit coordinates while retaining their declaration order."""
    indices = _calibration_space().indices_for_groups(("process",))

    assert jnp.array_equal(indices, jnp.array([1], dtype=jnp.int32))


def test_frozen_fit_round_trips_json_and_keeps_physical_values(tmp_path: Path) -> None:
    """Persist an ordered physical vector without applying coordinate normalization scales."""
    space = ParameterSpace(
        (ParameterCoordinate("gain", "['gain']", 0.0, 4.0, scale=100.0, unit="dimensionless"),),
        {"gain": 2.0},
    )
    fit = FrozenFit.from_vector(space, jnp.asarray([3.25]))
    path = tmp_path / "fit.json"

    fit.save(path)
    loaded = FrozenFit.load(path)
    rescaled_space = ParameterSpace(
        (ParameterCoordinate("gain", "['gain']", 0.0, 4.0, scale=0.01, unit="dimensionless"),),
        {"gain": 2.0},
    )

    assert loaded == fit
    assert fit.values == (3.25,)
    assert jnp.array_equal(loaded.values_for(space), jnp.asarray([3.25]))
    assert jnp.array_equal(loaded.values_for(rescaled_space), jnp.asarray([3.25]))


def test_frozen_fit_rejects_a_different_parameter_space() -> None:
    """Require a frozen vector to retain the fitted coordinate identities and units."""
    space = ParameterSpace((ParameterCoordinate("gain", "['gain']", 0.0, 4.0, unit="dimensionless"),), {"gain": 2.0})
    fit = FrozenFit.from_vector(space, jnp.asarray([3.0]))
    changed_space = ParameterSpace((ParameterCoordinate("gain", "['gain']", 0.0, 4.0, unit="m"),), {"gain": 2.0})

    with pytest.raises(ValueError, match="does not match the parameter space"):
        fit.values_for(changed_space)


def test_coordinate_rejects_invalid_bounds_and_scale() -> None:
    """Reject coordinate metadata that could create an invalid optimizer domain."""
    with pytest.raises(ValueError, match="bounds must be finite and ordered"):
        ParameterCoordinate("gain", "['gain']", 4.0, 0.0)
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        ParameterCoordinate("gain", "['gain']", 0.0, 4.0, scale=0.0)


def test_space_rejects_initial_values_outside_bounds() -> None:
    """Refuse a template whose own values lie outside the declared search box."""
    with pytest.raises(ValueError, match="outside their declared bounds"):
        ParameterSpace((ParameterCoordinate("gain", "['gain']", 0.0, 1.0),), {"gain": 2.0})


def test_space_rejects_unknown_groups() -> None:
    """Fail early when staged fit groups cannot be resolved."""
    with pytest.raises(ValueError, match="unknown parameter groups"):
        _calibration_space().indices_for_groups(("missing",))


def test_space_views_work_inside_jit() -> None:
    """Keep ordered coordinate views usable by compiled numeric consumers."""
    space = _calibration_space()

    def scale_values(values: jax.Array) -> jax.Array:
        return values / space.scales

    scaled = jax.jit(scale_values)(space.encode(space.template))

    assert jnp.allclose(scaled, jnp.array([1.0, 3.0]))
