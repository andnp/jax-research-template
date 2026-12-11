"""Contract tests for the two-film interface closure with a concentration-dependent enhancement."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from process_control.gas_transfer.two_film_interface import interface_concentration

_R = 8.314
_T_K = 293.0
_HENRY_PA_M3_PER_MOL = 864.0
_K_L = 2.5e-4
_K_G = 4.2e-3
_M = _HENRY_PA_M3_PER_MOL / (_R * _T_K)


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _constant(value: float) -> Callable[[jax.Array], jax.Array]:
    def enhancement(c: jax.Array) -> jax.Array:
        return value + 0.0 * c

    return enhancement


def _bulk_enhancement(c: jax.Array) -> jax.Array:
    return 1.0 + 0.5 / (1.0 + c)


class TestConstantEnhancement:
    def test_matches_closed_form(self):
        """With a constant E the interface concentration has the explicit two-film solution."""
        c_l, c_g, e = 1.0, 0.5, 3.0

        result = interface_concentration(c_l, c_g, 2.0, _K_G, _K_L, _constant(e))

        closed = c_l + _K_G * (c_g - 2.0 * c_l) / (2.0 * _K_G + e * _K_L)
        assert float(result.concentration) == pytest.approx(closed, rel=1e-6)
        assert float(result.enhancement) == pytest.approx(e, rel=1e-12)


class TestLimits:
    def test_gas_film_control_drives_interface_to_equilibrium_with_gas(self):
        """When the gas film dominates resistance, C* approaches C_G / m."""
        c_l, c_g, m = 1.0, 0.5, 2.0

        result = interface_concentration(c_l, c_g, m, 1.0, 1e-6, _constant(1.0))

        assert float(result.concentration) == pytest.approx(c_g / m, rel=1e-5)

    def test_liquid_film_control_pins_interface_to_bulk_liquid(self):
        """When the enhanced liquid film dominates resistance, C* approaches C_L."""
        c_l, c_g, m = 1.0, 0.5, 2.0

        result = interface_concentration(c_l, c_g, m, 1e-6, 1.0, _constant(1.0))

        assert float(result.concentration) == pytest.approx(c_l, rel=1e-5)


class TestFluxContinuity:
    def test_gas_and_enhanced_liquid_fluxes_balance_at_interface(self):
        """The gas-film flux equals the enhanced liquid-film flux at the solved interface."""
        c_l, c_g, m = 1.0, 0.5, 2.0

        result = interface_concentration(c_l, c_g, m, _K_G, _K_L, _bulk_enhancement)

        c_star = float(result.concentration)
        gas_flux = _K_G * (c_g - m * c_star)
        liquid_flux = float(result.enhancement) * _K_L * (c_star - c_l)
        assert gas_flux == pytest.approx(liquid_flux, rel=1e-6)


class TestStripping:
    def test_interface_lies_between_bulk_liquid_and_equilibrium_and_flux_is_negative(self):
        """With C_G < m C_L the liquid is stripped: C* sits between C_L and C_G / m, and the gas-film flux is negative."""
        c_l, c_g, m = 1.0, 0.5, 2.0

        result = interface_concentration(c_l, c_g, m, _K_G, _K_L, _bulk_enhancement)

        c_star = float(result.concentration)
        assert c_l > c_star > c_g / m
        assert _K_G * (c_g - m * c_star) < 0.0


class TestVilmainClosure:
    @pytest.mark.parametrize(("enhancement", "expected_ratio"), [(1.0, 0.85), (10.0, 0.37)])
    def test_pure_liquid_interface_ratio_matches_vilmain_figure_3(self, enhancement: float, expected_ratio: float):
        """With C_L = 0 the interface ratio C* / (C_G / m) is (1 + R T E k_L / (H k_G))^-1, as Vilmain Fig. 3 quotes."""
        result = interface_concentration(0.0, 1.0, _M, _K_G, _K_L, _constant(enhancement))

        ratio = float(result.concentration) / (1.0 / _M)
        analytic = 1.0 / (1.0 + _R * _T_K * enhancement * _K_L / (_HENRY_PA_M3_PER_MOL * _K_G))
        assert ratio == pytest.approx(analytic, rel=1e-6)
        assert ratio == pytest.approx(expected_ratio, abs=0.01)


class TestTransforms:
    def test_jit_and_vmap_match_eager_values_over_gas_batch(self):
        c_g_batch = jnp.array([0.2, 0.5, 1.5])

        def solve(c_g: jax.Array) -> jax.Array:
            return interface_concentration(1.0, c_g, 2.0, _K_G, _K_L, _bulk_enhancement).concentration

        eager = jnp.stack([solve(c_g) for c_g in c_g_batch])

        assert jnp.allclose(jax.jit(jax.vmap(solve))(c_g_batch), eager, rtol=1e-10)
