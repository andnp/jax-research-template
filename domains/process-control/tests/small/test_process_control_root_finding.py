"""Tests for the fixed-step bisection shared by the process-control closures."""

import jax
import jax.numpy as jnp
import pytest
from process_control.root_finding import bisect_decreasing

_STEPS = 40


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _two_minus_square(x: jax.Array) -> jax.Array:
    return 2.0 - x**2


def test_finds_known_root_within_bisection_resolution():
    root = bisect_decreasing(_two_minus_square, 0.0, 3.0, _STEPS)

    assert float(root) == pytest.approx(float(jnp.sqrt(2.0)), abs=3.0 / 2**_STEPS)


def test_vmap_over_brackets_matches_eager_solves():
    lower = jnp.array([0.0, 0.0, 1.0])
    upper = jnp.array([3.0, 2.0, 3.0])

    def solve(lo: jax.Array, hi: jax.Array) -> jax.Array:
        return bisect_decreasing(_two_minus_square, lo, hi, _STEPS)

    batched = jax.vmap(solve)(lower, upper)
    eager = jnp.stack([bisect_decreasing(_two_minus_square, lo, hi, _STEPS) for lo, hi in zip(lower, upper, strict=True)])

    assert jnp.array_equal(batched, eager)
    assert jnp.max(jnp.abs(batched - jnp.sqrt(2.0))) < 3.0 / 2**_STEPS


def test_residual_is_never_evaluated_at_bracket_endpoints():
    """A residual that diverges at 0 must not be called there, since the chlorine residual divides by x."""
    root = bisect_decreasing(lambda x: 1.0 / x - 1.0, 0.0, 4.0, _STEPS)

    assert float(root) == pytest.approx(1.0, abs=4.0 / 2**_STEPS)
