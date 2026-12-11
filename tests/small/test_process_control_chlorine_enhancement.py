"""Tests for the Vilmain chlorine enhancement of H2S liquid-film absorption."""

import jax
import jax.numpy as jnp
import pytest
from jax.typing import ArrayLike
from process_control.chemistry import chlorine_enhancement as ce
from process_control.chemistry.reactive_absorption import enhancement_factor
from process_control.fluids import ionic_diffusivity as ionic

_T_K = 293.0
_R = 8.314
_D_H2S = 1.75e-9
_D_HOCL = float(ionic.hypochlorous_acid_diffusivity_m2_per_s(_T_K))
_D_OCL = float(ionic.hypochlorite_diffusivity_m2_per_s(_T_K))
_K6 = ce.H2S_HYPOCHLORITE_RATE_M3_PER_MOL_S
_K7 = ce.H2S_HYPOCHLOROUS_RATE_M3_PER_MOL_S
_K_L = 2.5e-4
_K_G = 4.2e-3
_HENRY_PA_M3_PER_MOL = 864.0
_NAOCL_G_PER_MOL = 74.44
_CLOH_PKA_COEFFS = (3000.0, -10.0686, 0.0253)


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _enhancement(c_star: ArrayLike, c_hocl: ArrayLike, c_ocl: ArrayLike, k_l: ArrayLike = _K_L):
    return ce.chlorine_enhancement(c_star, c_hocl, c_ocl, k_l, _D_H2S, _D_HOCL, _D_OCL)


def _vilmain_closure(ph: float, naocl_ppm: float, gas_mol_per_m3: float):
    """Interface H2S and HOCl ratio from Vilmain's two-film closure, as in Table 4 of Vilmain et al. (2014)."""
    total = naocl_ppm / _NAOCL_G_PER_MOL
    pka = _CLOH_PKA_COEFFS[0] / _T_K + _CLOH_PKA_COEFFS[1] + _CLOH_PKA_COEFFS[2] * _T_K
    c_hocl = total / (1.0 + 10.0 ** (ph - pka))
    c_ocl = total - c_hocl
    c_eq = _R * _T_K * gas_mol_per_m3 / _HENRY_PA_M3_PER_MOL
    enhancement = 1.0
    for _ in range(50):
        c_star = c_eq / (1.0 + _R * _T_K * enhancement * _K_L / (_HENRY_PA_M3_PER_MOL * _K_G))
        result = _enhancement(c_star, c_hocl, c_ocl)
        enhancement = float(result.enhancement)
    return c_star, float(result.hypochlorous_interface_ratio)


class TestNoChlorine:
    def test_enhancement_is_exactly_one_without_chlorine(self):
        """With no free chlorine there is no reaction to enhance absorption, so E must be exactly 1."""
        result = _enhancement(1e-4, 0.0, 0.0)
        assert float(result.enhancement) == 1.0


class TestInterfaceBalance:
    @pytest.mark.parametrize(
        ("c_star", "c_hocl", "c_ocl"),
        [(1e-5, 1.0, 0.5), (1e-4, 0.2, 2.0), (1e-6, 3.0, 0.1)],
    )
    def test_solution_satisfies_bulk_and_film_enhancement_equations(self, c_star: float, c_hocl: float, c_ocl: float):
        """The solved interface ratios must make the bulk-reagent balance (eq 42) and the film factor (eqs 43-44) agree."""
        result = _enhancement(c_star, c_hocl, c_ocl)
        x = float(result.hypochlorous_interface_ratio)
        y = float(result.hypochlorite_interface_ratio)

        bulk = 1.0 + (_D_HOCL / _D_H2S) * (c_hocl / c_star) * (1.0 - x) + (_D_OCL / _D_H2S) * (c_ocl / c_star) * (1.0 - y)
        m2 = _D_H2S * (_K7 * c_hocl * x + _K6 * c_ocl * y) / _K_L**2
        film = float(enhancement_factor(jnp.sqrt(m2)))

        assert bulk == pytest.approx(film, rel=1e-4)
        assert float(result.enhancement) == pytest.approx(film, rel=1e-4)


class TestOndaReagentProfile:
    def test_rate_constants_are_vilmains_printed_values(self):
        """Vilmain section 4.5.2: k6 = 6.75e6 and k7 = 1.62e5 L/(mol s) at 293 K, here in m3/(mol s)."""
        assert _K6 == pytest.approx(6.75e6 * 1e-3, rel=1e-12)
        assert _K7 == pytest.approx(1.62e5 * 1e-3, rel=1e-12)

    @pytest.mark.parametrize(("c_star", "c_hocl", "c_ocl"), [(0.05, 0.05, 0.05), (1e-3, 1e-3, 1e-3), (1e-5, 1.0, 0.5)])
    def test_interface_ratios_satisfy_eq45(self, c_star: float, c_hocl: float, c_ocl: float):
        """y follows from x by eq 45, with the diffusivity ratio D_ClOH/D_ClO- and k6/k7, including partly depleted films."""
        result = _enhancement(c_star, c_hocl, c_ocl)
        x = float(result.hypochlorous_interface_ratio)
        r = (_D_HOCL / _D_OCL) * (6.75e6 / 1.62e5)
        expected_y = (1.0 - r * (1.0 - x) / 6.0) / (1.0 + 5.0 / 6.0 * r * (1.0 - x) / x)
        assert float(result.hypochlorite_interface_ratio) == pytest.approx(max(expected_y, 0.0), rel=1e-6, abs=1e-9)

    def test_hypochlorite_is_exhausted_at_the_interface_when_hocl_depletes_far(self):
        """Once r(1 - x) > 6 eq 45 turns negative; ClO- is then exhausted at the interface and y is held at zero."""
        result = _enhancement(1.0, 1e-3, 1e-3)
        x = float(result.hypochlorous_interface_ratio)
        r = (_D_HOCL / _D_OCL) * (6.75e6 / 1.62e5)
        assert r * (1.0 - x) > 6.0
        assert float(result.hypochlorite_interface_ratio) == 0.0


class TestPseudoFirstOrderLimit:
    def test_large_chlorine_excess_gives_pseudo_first_order_enhancement(self):
        """With chlorine far in excess of the interface H2S, the reagent is not depleted and E is Ha / tanh(Ha)."""
        result = _enhancement(1e-6, 1.0, 1.0)
        hatta = jnp.sqrt(_D_H2S * (_K7 * 1.0 + _K6 * 1.0)) / _K_L

        assert float(result.hypochlorous_interface_ratio) == pytest.approx(1.0, rel=1e-2)
        assert float(result.hypochlorite_interface_ratio) == pytest.approx(1.0, rel=1e-2)
        assert float(result.enhancement) == pytest.approx(float(enhancement_factor(hatta)), rel=1e-3)


class TestChlorineRaisesEnhancement:
    @pytest.mark.parametrize("scale", [2.0, 4.0])
    def test_enhancement_increases_with_free_chlorine_at_fixed_split(self, scale: float):
        """Scaling both chlorine forms by the same factor keeps the pH split and must raise the enhancement."""
        base = float(_enhancement(1e-5, 1.0, 0.5).enhancement)
        scaled = float(_enhancement(1e-5, scale, scale * 0.5).enhancement)

        assert scaled > base


class TestVilmainTable4Interface:
    @pytest.mark.parametrize(
        ("ph", "naocl_ppm", "gas_e3"),
        [
            (4.90, 293, 1.50),
            (4.94, 222, 2.50),
            (5.59, 278, 1.19),
            (5.80, 45, 2.17),
            (5.88, 170, 2.05),
            (5.99, 351, 1.78),
            (6.04, 202, 1.21),
            (6.50, 187, 1.47),
            (6.94, 269, 0.39),
            (7.53, 257, 0.46),
            (7.53, 265, 0.25),
        ],
    )
    def test_hypochlorous_interface_ratio_stays_near_one(self, ph: float, naocl_ppm: float, gas_e3: float):
        """Vilmain Table 4 footnote: x was between 0.98 and 1.00 for every experiment."""
        _, x = _vilmain_closure(ph, naocl_ppm, gas_e3 * 1e-3)

        assert 0.98 <= x <= 1.0


class TestBatchedEvaluation:
    def test_jit_and_vmap_match_eager_scalar_calls(self):
        """Batched and jitted evaluation over interface H2S must reproduce the eager scalar results."""
        c_star = jnp.array([1e-6, 1e-5, 1e-4])
        c_hocl = jnp.array(1.0)
        c_ocl = jnp.array(0.5)

        def interface_enhancement(s: jax.Array):
            return _enhancement(s, c_hocl, c_ocl).enhancement

        batched = jax.jit(jax.vmap(interface_enhancement))(c_star)
        eager = jnp.stack([_enhancement(s, c_hocl, c_ocl).enhancement for s in c_star])

        assert jnp.allclose(batched, eager, rtol=1e-5)


class TestSinglePrecision:
    @pytest.mark.parametrize(("c_star", "c_hocl", "c_ocl"), [(1e-6, 3.0, 0.1), (1e-5, 1.0, 0.5), (1e-4, 0.2, 2.0)])
    def test_float32_enhancement_matches_the_reagent_balance(self, c_star: float, c_hocl: float, c_ocl: float):
        """The benchmark runs in float32, where x sits within 1e-6 of 1; E must still match eq 42 to x's resolution."""
        with jax.enable_x64(False):
            result = _enhancement(c_star, c_hocl, c_ocl)
        x = float(result.hypochlorous_interface_ratio)
        y = float(result.hypochlorite_interface_ratio)
        bulk = 1.0 + (_D_HOCL / _D_H2S) * (c_hocl / c_star) * (1.0 - x) + (_D_OCL / _D_H2S) * (c_ocl / c_star) * (1.0 - y)
        # float32 resolves x only to about 6e-8, which the c_hocl/c_star ratio of up to 3e6 amplifies in eq 42.
        assert float(result.enhancement) == pytest.approx(bulk, rel=1e-3)
