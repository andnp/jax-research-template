import jax.numpy as jnp
import pytest
from process_control.acceptance import Coordinate, ParameterVector


def _coordinate(path: str = "T101.outlet.cd", unit: str = "m3/h") -> Coordinate:
    return Coordinate(path=path, value=0.5, unit=unit, low=0.1, high=1.0, source="fit report 7")


def test_digest_is_stable_for_identical_vectors() -> None:
    """Two vectors with the same paths, units and values share a digest."""
    first = ParameterVector(jnp.array([0.5]), (_coordinate(),))
    second = ParameterVector(jnp.array([0.5]), (_coordinate(),))

    assert first.digest() == second.digest()


def test_digest_changes_when_a_value_changes() -> None:
    """A single changed parameter value yields a different digest."""
    base = ParameterVector(jnp.array([0.5]), (_coordinate(),))
    perturbed = ParameterVector(jnp.array([0.5000001]), (_coordinate(),))

    assert base.digest() != perturbed.digest()


def test_digest_changes_when_a_unit_changes() -> None:
    """Relabelling a coordinate with another valid unit changes the digest."""
    base = ParameterVector(jnp.array([0.5]), (_coordinate(unit="m3/h"),))
    relabelled = ParameterVector(jnp.array([0.5]), (_coordinate(unit="L/min"),))

    assert base.digest() != relabelled.digest()


def test_unknown_unit_is_rejected() -> None:
    """A unit label outside the registry cannot form a parameter vector."""
    with pytest.raises(ValueError):
        ParameterVector(jnp.array([0.5]), (_coordinate(unit="furlongs"),))


def test_mismatched_value_count_is_rejected() -> None:
    """The flat array must have exactly one entry per coordinate."""
    with pytest.raises(ValueError):
        ParameterVector(jnp.array([0.5, 0.2]), (_coordinate(),))


def test_duplicate_paths_are_rejected() -> None:
    """Each coordinate path names one parameter."""
    with pytest.raises(ValueError):
        ParameterVector(jnp.array([0.5, 0.5]), (_coordinate(), _coordinate()))
