"""Sharp-edged circular orifice discharge: Torricelli efflux in SI units."""

import math

import jax
import jax.numpy as jnp
import pytest
from process_control.units.hydraulics import GRAVITY_M_PER_S2, orifice_flow

DIAMETER_M = 0.0048


def _hand_m3_per_s(cd: float, diameter_m: float, head_m: float) -> float:
    return cd * math.pi * diameter_m**2 / 4.0 * math.sqrt(2.0 * GRAVITY_M_PER_S2 * head_m)


class TestOrificeLaw:
    @pytest.mark.parametrize("head_m", [0.05, 0.25, 1.0, 2.0])
    def test_matches_torricelli_at_known_heads(self, head_m: float):
        """Q = C_d (pi d^2 / 4) sqrt(2 g h), in m3/s."""
        assert float(orifice_flow(0.6, DIAMETER_M, jnp.asarray(head_m))) == pytest.approx(_hand_m3_per_s(0.6, DIAMETER_M, head_m), rel=1e-5)

    def test_zero_without_head(self):
        """An empty or dry orifice discharges nothing, including for negative head."""
        assert float(orifice_flow(0.6, DIAMETER_M, jnp.asarray(0.0))) == 0.0
        assert float(orifice_flow(0.6, DIAMETER_M, jnp.asarray(-0.3))) == 0.0

    def test_flow_scales_with_discharge_coefficient_and_diameter_squared(self):
        """Doubling C_d doubles the flow and doubling the diameter quadruples it."""
        base = float(orifice_flow(0.6, DIAMETER_M, jnp.asarray(0.5)))
        assert float(orifice_flow(1.2, DIAMETER_M, jnp.asarray(0.5))) == pytest.approx(2.0 * base, rel=1e-5)
        assert float(orifice_flow(0.6, 2.0 * DIAMETER_M, jnp.asarray(0.5))) == pytest.approx(4.0 * base, rel=1e-5)

    def test_gradients_are_finite_at_and_just_above_zero_head(self):
        """Gradients wrt head and C_d stay finite at h = 0 and at a tiny positive head; no NaN from the square root."""

        def flow(cd: jax.Array, head: jax.Array) -> jax.Array:
            return orifice_flow(cd, DIAMETER_M, head)

        grad = jax.grad(flow, argnums=(0, 1))
        for head in (0.0, 1e-9):
            grad_cd, grad_head = grad(jnp.asarray(0.6), jnp.asarray(head))
            assert math.isfinite(float(grad_cd))
            assert math.isfinite(float(grad_head))

    def test_jit_and_vmap_match_the_scalar_law(self):
        """The jitted, batched law agrees with the scalar law across a head vector, including a dry entry."""
        heads = jnp.asarray([0.0, 0.1, 0.5, 1.5])
        def flow(head: jax.Array) -> jax.Array:
            return orifice_flow(0.6, DIAMETER_M, head)

        batched = jax.jit(jax.vmap(flow))(heads)
        expected = jnp.stack([orifice_flow(0.6, DIAMETER_M, head) for head in heads])
        assert jnp.allclose(batched, expected, rtol=1e-6)
        assert float(batched[0]) == 0.0
