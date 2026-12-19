"""Linear-characteristic throttle under head: the liquid sizing equation with a rated-flow limit."""

import math

import jax
import jax.numpy as jnp
import pytest
from process_control.units.hydraulics import throttled_flow

RATED_M3_PER_S = 0.5 / 60.0
REFERENCE_HEAD_M = 4.0


def _flow(coefficient: float, opening: float, head_m: float) -> float:
    return float(throttled_flow(coefficient, opening, RATED_M3_PER_S, jnp.asarray(head_m), REFERENCE_HEAD_M))


class TestThrottledFlow:
    @pytest.mark.parametrize(("opening", "head_m"), [(1.0, 4.0), (0.5, 2.0), (1.5, 1.0)])
    def test_follows_opening_times_root_head_below_the_rating(self, opening: float, head_m: float):
        """Q = Q_r k x sqrt(h / h_r) while that stays under the rated flow."""
        expected = RATED_M3_PER_S * 0.6 * opening * math.sqrt(head_m / REFERENCE_HEAD_M)
        assert _flow(0.6, opening, head_m) == pytest.approx(expected, rel=1e-6)

    def test_is_limited_to_the_rated_flow(self):
        """A wide opening at high head passes the rated flow and no more."""
        assert _flow(0.6, 2.0, 9.0) == pytest.approx(RATED_M3_PER_S, rel=1e-6)

    def test_is_zero_without_opening_or_head(self):
        """A closed or negative opening, or a dry vessel, passes nothing."""
        assert _flow(0.6, 0.0, 4.0) == 0.0
        assert _flow(0.6, -1.0, 4.0) == 0.0
        assert _flow(0.6, 1.0, 0.0) == 0.0

    def test_gradients_are_finite_at_zero_head(self):
        """No NaN from the square root at an empty vessel."""

        def flow(coefficient: jax.Array, head_m: jax.Array) -> jax.Array:
            return throttled_flow(coefficient, 1.0, RATED_M3_PER_S, head_m, REFERENCE_HEAD_M)

        grad = jax.grad(flow, argnums=(0, 1))
        assert all(bool(jnp.isfinite(value)) for value in grad(jnp.asarray(0.6), jnp.asarray(0.0)))
