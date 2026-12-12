"""Tests for acid-base enhancement factors, checked against Biard & Couvert 2013 and Azizi et al. 2014."""

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.acid_base_enhancement import (
    H2SAcidBaseConstants,
    H2SLiquor,
    dissociation_enhancement,
    h2s_acid_base_enhancement,
    proton_exchange_enhancement,
    recombination_enhancement,
)
from process_control.chemistry.reactive_absorption import co2_diffusivity_m2_per_s
from process_control.fluids.ionic_diffusivity import (
    bicarbonate_diffusivity_m2_per_s,
    carbonate_diffusivity_m2_per_s,
    hydrogen_ion_diffusivity_m2_per_s,
    hydroxide_diffusivity_m2_per_s,
)
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s

_T_K = 293.15
_T3_D_H2S = 1.75e-9  # Biard & Couvert 2013 Table 3, also used for HS-
_T3_D_OH = 5.17e-9
_T3_D_H = 9.16e-9
_PKA_H2S = 7.08
_PKW = 14.15
_PKA1_CARBONATE = 6.35
_PKA2_CARBONATE = 10.33
_CONSTANTS = H2SAcidBaseConstants(
    h2s_log_ka=-_PKA_H2S,
    water_log_kw=-_PKW,
    carbonate_log_ka1=-_PKA1_CARBONATE,
    carbonate_log_ka2=-_PKA2_CARBONATE,
)
_INTERFACE_H2S = 8.1e-3  # mol/m3, Biard's 8.1e-6 mol/L
_TOTAL_SULFIDE = 0.5
_TOTAL_CARBONATE = 2.0


def _printed_eq16(
    interface_a: jax.Array | float,
    bulk_a: jax.Array | float,
    bulk_b: jax.Array | float,
    bulk_c: jax.Array | float,
    bulk_d: jax.Array | float,
    k: jax.Array | float,
    da: jax.Array | float,
    db: jax.Array | float,
    dc: jax.Array | float,
    dd: jax.Array | float,
) -> jax.Array:
    root = jnp.sqrt(
        (dd / dc * bulk_d + dd / db * k * interface_a - bulk_c) ** 2
        + 4 * k * interface_a * (dd / dc * bulk_b + dd / db * bulk_c)
    )
    return 1 + dc / (2 * da * (interface_a - bulk_a)) * (root - dd / dc * bulk_d - dd / db * k * interface_a - bulk_c)


def _printed_eq22(
    interface_a: jax.Array | float,
    bulk_a: jax.Array | float,
    bulk_c: jax.Array | float,
    bulk_d: jax.Array | float,
    k: jax.Array | float,
    da: jax.Array | float,
    dc: jax.Array | float,
    dd: jax.Array | float,
) -> jax.Array:
    sum_term = dd * bulk_d + dc * bulk_c
    root = jnp.sqrt(sum_term**2 - 4 * (1 - interface_a / bulk_a) * dd * bulk_d * dc * bulk_c)
    return 1 + (root - sum_term) / (2 * da * (interface_a - bulk_a))


def _liquid_diffusivities() -> dict[str, float]:
    """Diffusivities the composition uses at _T_K; HS- takes the molecular H2S value."""
    d_h2s = float(h2s_liquid_diffusivity_m2_per_s(_T_K - 273.15))
    return {
        "h2s": d_h2s,
        "hs": d_h2s,
        "oh": float(hydroxide_diffusivity_m2_per_s(_T_K)),
        "h": float(hydrogen_ion_diffusivity_m2_per_s(_T_K)),
        "co3": float(carbonate_diffusivity_m2_per_s(_T_K)),
        "hco3": float(bicarbonate_diffusivity_m2_per_s(_T_K)),
        "co2": float(co2_diffusivity_m2_per_s(_T_K)),
    }


def _speciated_liquor(ph: float, total_sulfide: float, total_carbonate: float) -> H2SLiquor:
    """Split totals (mol/m3) into species with alpha fractions at the given pH."""
    h = 10.0**-ph
    ka = 10.0**-_PKA_H2S
    ka1 = 10.0**-_PKA1_CARBONATE
    ka2 = 10.0**-_PKA2_CARBONATE
    carbonate_denominator = h * h + ka1 * h + ka1 * ka2
    return H2SLiquor(
        h2s=total_sulfide * h / (h + ka),
        bisulfide=total_sulfide * ka / (h + ka),
        hydroxide=10.0 ** (ph - _PKW) * 1000,
        hydrogen_ion=h * 1000,
        carbonate=total_carbonate * ka1 * ka2 / carbonate_denominator,
        bicarbonate=total_carbonate * ka1 * h / carbonate_denominator,
        dissolved_co2=total_carbonate * h * h / carbonate_denominator,
    )


class TestPrimitivesMatchPrintedEquations:
    @pytest.mark.parametrize("interface_a", [1.5, 2.5, 4.0])
    def test_proton_exchange_matches_eq16(self, interface_a: float):
        k, bulk_a, bulk_b, bulk_c = 0.5, 2.0, 1.5, 0.8
        bulk_d = k * bulk_a * bulk_b / bulk_c
        args = (interface_a, bulk_a, bulk_b, bulk_c, bulk_d, k, 1.3, 1.1, 0.9, 2.1)
        assert float(proton_exchange_enhancement(*args)) == pytest.approx(float(_printed_eq16(*args)), rel=1e-6)

    @pytest.mark.parametrize("interface_a", [1.5, 2.5, 4.0])
    def test_dissociation_matches_eq22(self, interface_a: float):
        k, bulk_a, bulk_c = 0.5, 2.0, 0.8
        bulk_d = k * bulk_a / bulk_c
        args = (interface_a, bulk_a, bulk_c, bulk_d, k, 1.3, 0.9, 2.1)
        assert float(dissociation_enhancement(*args)) == pytest.approx(float(_printed_eq22(*args)), rel=1e-6)


class TestBiardFigure3aRecombination:
    @pytest.mark.parametrize(("ph", "expected"), [(9, 3.5), (10, 26.0), (11, 250.0)])
    def test_instantaneous_enhancement_matches_figure(self, ph: float, expected: float):
        """Biard Fig 3a: C_A* = 8.1e-6 mol/L, K = 1.18e7 L/mol; read off a log-scale figure, so rel=0.05."""
        interface_a = 8.1e-6 * 1000
        hydroxide = 10.0 ** (ph - _PKW) * 1000
        k = 1.18e7 / 1000
        e = recombination_enhancement(interface_a, hydroxide, k, _T3_D_H2S, _T3_D_OH, _T3_D_H2S)
        assert float(e) == pytest.approx(expected, rel=0.05)


class TestBiardFigure2Dissociation:
    @pytest.mark.parametrize(
        ("interface_mol_l", "total_mol_l", "expected"),
        [
            (8.1e-6, 5.1e-5, 1.01),
            (8.1e-6, 1.0e-6, 1.19),
            (8.1e-8, 5.1e-7, 1.77),
            # Biard's Table 2 prints 8.1e-7 here, but Fig 2 is reproduced only with 8.1e-8, which is
            # also what 1 mg/m3 of gas H2S gives at equilibrium (H = 864 Pa m3/mol); Table 2 is taken as a misprint.
            (8.1e-8, 1.0e-8, 3.27),
        ],
    )
    def test_plateau_at_ph_10_matches_figure(self, interface_mol_l: float, total_mol_l: float, expected: float):
        """Biard Fig 2 plateau at pH 10, K = 8.3e-8 mol/L; figure read to +-0.02."""
        ph = 10.0
        k = 8.3e-8 * 1000
        total = total_mol_l * 1000
        bulk_a = total / (1 + 10.0 ** (ph - _PKA_H2S))
        bulk_c = total - bulk_a
        bulk_d = 10.0**-ph * 1000
        e = dissociation_enhancement(interface_mol_l * 1000, bulk_a, bulk_c, bulk_d, k, _T3_D_H2S, _T3_D_H2S, _T3_D_H)
        assert float(e) == pytest.approx(expected, abs=0.02)


class TestDegenerateLiquor:
    def test_fresh_water_at_zero_interface_h2s_is_finite(self):
        """Sulfide- and carbonate-free liquor with no interfacial H2S gives 0/0 in the printed forms; the carbonate terms are 1."""
        liquor = H2SLiquor(
            h2s=0.0, bisulfide=0.0, hydroxide=1e-1, hydrogen_ion=1e-7, carbonate=0.0, bicarbonate=0.0, dissolved_co2=0.0
        )
        e_ab = h2s_acid_base_enhancement(0.0, liquor, _CONSTANTS, _T_K)
        assert bool(jnp.isfinite(e_ab))

    def test_gradient_is_finite_where_the_radicand_clamps(self):
        """Differentiating through a stripping state whose radicand clamps at zero must not give inf or NaN."""

        def enhancement(interface_a: jax.Array) -> jax.Array:
            return jnp.asarray(proton_exchange_enhancement(interface_a, 1.0, 0.0, 0.0, 0.0, 2.0, 1.75e-9, 1e-9, 1.75e-9, 1e-9))

        assert bool(jnp.isfinite(jax.grad(enhancement)(jnp.asarray(0.0))))


class TestComposition:
    def test_carbonate_terms_are_unity_without_carbonate(self):
        d = _liquid_diffusivities()
        liquor = H2SLiquor(
            h2s=0.3,
            bisulfide=0.2,
            hydroxide=2e-3,
            hydrogen_ion=1e-5,
            carbonate=0.0,
            bicarbonate=0.0,
            dissolved_co2=0.0,
        )
        k_ho = 10.0 ** (_PKW - _PKA_H2S) / 1000
        k_h2o = 10.0**-_PKA_H2S * 1000
        e_ho = recombination_enhancement(_INTERFACE_H2S, liquor.hydroxide, k_ho, d["h2s"], d["oh"], d["hs"])
        e_h2o = dissociation_enhancement(
            _INTERFACE_H2S, liquor.h2s, liquor.bisulfide, liquor.hydrogen_ion, k_h2o, d["h2s"], d["hs"], d["h"]
        )
        e_ab = h2s_acid_base_enhancement(_INTERFACE_H2S, liquor, _CONSTANTS, _T_K)
        assert float(e_ab) == pytest.approx(float(e_ho + e_h2o - 1), rel=1e-6)

    def test_carbonate_bearing_liquor_is_sum_of_four_primitives_minus_three(self):
        d = _liquid_diffusivities()
        liquor = _speciated_liquor(9.5, _TOTAL_SULFIDE, _TOTAL_CARBONATE)
        k_ho = 10.0 ** (_PKW - _PKA_H2S) / 1000
        k_h2o = 10.0**-_PKA_H2S * 1000
        k_co3 = 10.0 ** (_PKA2_CARBONATE - _PKA_H2S)
        k_hco3 = 10.0 ** (_PKA1_CARBONATE - _PKA_H2S)
        e_ho = recombination_enhancement(_INTERFACE_H2S, liquor.hydroxide, k_ho, d["h2s"], d["oh"], d["hs"])
        e_h2o = dissociation_enhancement(
            _INTERFACE_H2S, liquor.h2s, liquor.bisulfide, liquor.hydrogen_ion, k_h2o, d["h2s"], d["hs"], d["h"]
        )
        e_co3 = proton_exchange_enhancement(
            _INTERFACE_H2S,
            liquor.h2s,
            liquor.carbonate,
            liquor.bisulfide,
            liquor.bicarbonate,
            k_co3,
            d["h2s"],
            d["co3"],
            d["hs"],
            d["hco3"],
        )
        e_hco3 = proton_exchange_enhancement(
            _INTERFACE_H2S,
            liquor.h2s,
            liquor.bicarbonate,
            liquor.bisulfide,
            liquor.dissolved_co2,
            k_hco3,
            d["h2s"],
            d["hco3"],
            d["hs"],
            d["co2"],
        )
        e_ab = h2s_acid_base_enhancement(_INTERFACE_H2S, liquor, _CONSTANTS, _T_K)
        assert float(e_ab) == pytest.approx(float(e_ho + e_h2o + e_co3 + e_hco3 - 3), rel=1e-6)


class TestAzizi:
    def test_enhancement_rises_from_ph_8_to_11_at_fixed_totals(self):
        values = [
            float(
                h2s_acid_base_enhancement(
                    _INTERFACE_H2S,
                    _speciated_liquor(ph, _TOTAL_SULFIDE, _TOTAL_CARBONATE),
                    _CONSTANTS,
                    _T_K,
                )
            )
            for ph in (8.0, 9.0, 10.0, 11.0)
        ]
        assert values == sorted(values)
        assert values[-1] > values[0]


class TestTransforms:
    def test_vmap_and_jit_match_eager_calls(self):
        liquor = _speciated_liquor(10.0, _TOTAL_SULFIDE, _TOTAL_CARBONATE)
        interfaces = jnp.array([1e-3, 8.1e-3, 5e-2])

        def enhancement(interface: jax.Array):
            return h2s_acid_base_enhancement(interface, liquor, _CONSTANTS, _T_K)

        eager = jnp.stack([enhancement(c) for c in interfaces])
        vmapped = jax.vmap(enhancement)(interfaces)
        jitted = jax.jit(enhancement)(interfaces[1])
        assert jnp.allclose(vmapped, eager, rtol=1e-6)
        assert float(jitted) == pytest.approx(float(eager[1]), rel=1e-6)
