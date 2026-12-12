"""Tests for the liquid-phase ionic and oxidant diffusivities used in H2S enhancement factors."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from process_control.fluids import ionic_diffusivity as ionic

_SPECIES = [
    ionic.hydroxide_diffusivity_m2_per_s,
    ionic.hydrogen_ion_diffusivity_m2_per_s,
    ionic.carbonate_diffusivity_m2_per_s,
    ionic.bicarbonate_diffusivity_m2_per_s,
    ionic.hypochlorite_diffusivity_m2_per_s,
    ionic.hypochlorous_acid_diffusivity_m2_per_s,
]


class TestOxidantDiffusivitiesMatchVilmain:
    def test_hypochlorite_matches_vilmain_value_at_293_k(self):
        """Vilmain Table A.1 states 0.96e-9 m²/s at 293 K, printed to 2-3 significant figures, so rel=0.01 allows for rounding."""
        assert float(ionic.hypochlorite_diffusivity_m2_per_s(293.0)) == pytest.approx(0.96e-9, rel=0.01)

    def test_hypochlorous_acid_matches_vilmain_value_at_293_k(self):
        """Vilmain Table A.1 states 1.13e-9 m²/s at 293 K, printed to 2-3 significant figures, so rel=0.01 allows for rounding."""
        assert float(ionic.hypochlorous_acid_diffusivity_m2_per_s(293.0)) == pytest.approx(1.13e-9, rel=0.01)


class TestFreeIonDiffusivitiesMatchExpected:
    def test_hydroxide_is_within_5_percent_of_expected_at_298_k(self):
        """Free-ion Nernst expectation for OH⁻ is about 5.3e-9 m²/s at 298.15 K."""
        assert float(ionic.hydroxide_diffusivity_m2_per_s(298.15)) == pytest.approx(5.3e-9, rel=0.05)

    def test_hydrogen_ion_is_within_5_percent_of_expected_at_298_k(self):
        """Free-ion Nernst expectation for H⁺ is about 9.4e-9 m²/s at 298.15 K."""
        assert float(ionic.hydrogen_ion_diffusivity_m2_per_s(298.15)) == pytest.approx(9.4e-9, rel=0.05)


class TestDiffusivityTemperatureDependence:
    @pytest.mark.parametrize("species", _SPECIES, ids=lambda f: f.__name__)
    def test_diffusivity_increases_with_temperature_from_278_to_323_k(self, species: Callable[[jax.Array], jax.Array]):
        """Every species diffuses faster in warmer liquor over the 278–323 K operating range."""
        temps_k = jnp.linspace(278.0, 323.0, 46)
        values = species(temps_k)
        assert bool(jnp.all(jnp.diff(values) > 0.0))


class TestJitMatchesEager:
    def test_jit_compiled_hydroxide_matches_eager_call(self):
        """Calling under jax.jit gives the same value as calling eagerly."""
        eager = ionic.hydroxide_diffusivity_m2_per_s(298.15)
        jitted = jax.jit(ionic.hydroxide_diffusivity_m2_per_s)(298.15)
        assert float(jitted) == pytest.approx(float(eager), rel=1e-6)
