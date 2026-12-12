"""Tests for the H2S liquid-film enhancement that combines acid-base and free-chlorine reactions."""

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.acid_base_enhancement import (
    H2SAcidBaseConstants,
    H2SLiquor,
    h2s_acid_base_enhancement,
)
from process_control.chemistry.aqueous import DEFAULT_REGISTRY, WATER_AUTOIONIZATION
from process_control.chemistry.chlorine_enhancement import chlorine_enhancement
from process_control.fluids import ionic_diffusivity as ionic
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s
from process_control.units.h2s_scrubber.film_enhancement import FilmLiquor, h2s_film_enhancement

_T_K = jnp.asarray(293.15)
_T_C = 20.0
_INTERFACE_H2S = jnp.asarray(8.1e-3)
_K_L = 2.5e-4
_TOTAL_SULFIDE = 0.5
_TOTAL_CARBONATE = 2.0
_HOCL = 1.0e-3
_OCL = 4.0e-3


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _constants(temperature_k: jax.Array) -> H2SAcidBaseConstants:
    return H2SAcidBaseConstants(
        h2s_log_ka=DEFAULT_REGISTRY.get_family("sulfide").log_ka[0].evaluate(temperature_k).value,
        water_log_kw=WATER_AUTOIONIZATION.evaluate(temperature_k).value,
        carbonate_log_ka1=DEFAULT_REGISTRY.get_family("carbonate").log_ka[0].evaluate(temperature_k).value,
        carbonate_log_ka2=DEFAULT_REGISTRY.get_family("carbonate").log_ka[1].evaluate(temperature_k).value,
    )


def _speciated_liquor(ph: float, total_sulfide: float, total_carbonate: float) -> H2SLiquor:
    """Split totals (mol/m3) into species at the given pH, with fixed pKa values."""
    h = 10.0**-ph
    ka = 10.0**-7.08
    ka1 = 10.0**-6.35
    ka2 = 10.0**-10.33
    carbonate_denominator = h * h + ka1 * h + ka1 * ka2
    return H2SLiquor(
        h2s=total_sulfide * h / (h + ka),
        bisulfide=total_sulfide * ka / (h + ka),
        hydroxide=10.0 ** (ph - 14.15) * 1000,
        hydrogen_ion=h * 1000,
        carbonate=total_carbonate * ka1 * ka2 / carbonate_denominator,
        bicarbonate=total_carbonate * ka1 * h / carbonate_denominator,
        dissolved_co2=total_carbonate * h * h / carbonate_denominator,
    )


def _film_liquor(ph: float = 9.0, hocl: float = _HOCL, ocl: float = _OCL) -> FilmLiquor:
    return FilmLiquor(
        acid_base=_speciated_liquor(ph, _TOTAL_SULFIDE, _TOTAL_CARBONATE),
        hypochlorous_mol_per_m3=hocl,
        hypochlorite_mol_per_m3=ocl,
    )


def _enhancement(interface: jax.Array, liquor: FilmLiquor, temperature_k: jax.Array = _T_K) -> jax.Array:
    return h2s_film_enhancement(interface, liquor, _K_L, temperature_k)


class TestWithoutChlorine:
    def test_equals_acid_base_enhancement_alone(self):
        liquor = _film_liquor(hocl=0.0, ocl=0.0)
        expected = h2s_acid_base_enhancement(
            _INTERFACE_H2S, liquor.acid_base, _constants(_T_K), _T_K
        )
        assert float(_enhancement(_INTERFACE_H2S, liquor)) == pytest.approx(float(expected), rel=1e-6)


class TestWithChlorine:
    def test_equals_acid_base_plus_chlorine_minus_one(self):
        liquor = _film_liquor()
        e_ab = h2s_acid_base_enhancement(_INTERFACE_H2S, liquor.acid_base, _constants(_T_K), _T_K)
        e_cl = chlorine_enhancement(
            _INTERFACE_H2S,
            _HOCL,
            _OCL,
            _K_L,
            float(h2s_liquid_diffusivity_m2_per_s(_T_C)),
            float(ionic.hypochlorous_acid_diffusivity_m2_per_s(_T_K)),
            float(ionic.hypochlorite_diffusivity_m2_per_s(_T_K)),
        ).enhancement
        assert float(_enhancement(_INTERFACE_H2S, liquor)) == pytest.approx(float(e_ab + e_cl - 1.0), rel=1e-6)

    def test_chlorine_raises_enhancement_above_acid_base_alone(self):
        liquor = _film_liquor()
        without = _film_liquor(hocl=0.0, ocl=0.0)
        assert float(_enhancement(_INTERFACE_H2S, liquor)) > float(_enhancement(_INTERFACE_H2S, without))

    def test_enhancement_rises_with_free_chlorine_at_fixed_ph(self):
        values = [
            float(_enhancement(_INTERFACE_H2S, _film_liquor(hocl=scale * _HOCL, ocl=scale * _OCL)))
            for scale in (0.5, 1.0, 2.0)
        ]
        assert values == sorted(values)
        assert values[-1] > values[0]


class TestPhDependence:
    def test_enhancement_rises_from_ph_8_to_11_at_fixed_totals(self):
        values = [
            float(_enhancement(_INTERFACE_H2S, _film_liquor(ph=ph, hocl=0.0, ocl=0.0)))
            for ph in (8.0, 9.0, 10.0, 11.0)
        ]
        assert values == sorted(values)
        assert values[-1] > values[0]


class TestTransforms:
    def test_jit_and_vmap_over_interface_match_eager(self):
        liquor = _film_liquor()
        interfaces = jnp.array([1e-3, _INTERFACE_H2S, 5e-2])

        def enhancement(interface: jax.Array) -> jax.Array:
            return _enhancement(interface, liquor)

        eager = jnp.stack([enhancement(c) for c in interfaces])
        vmapped = jax.vmap(enhancement)(interfaces)
        jitted = jax.jit(enhancement)(interfaces[1])
        assert jnp.allclose(vmapped, eager, rtol=1e-6)
        assert float(jitted) == pytest.approx(float(eager[1]), rel=1e-6)
