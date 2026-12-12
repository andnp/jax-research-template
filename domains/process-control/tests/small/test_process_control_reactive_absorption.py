"""Hatta-number enhancement of CO2 absorption into caustic."""

import jax.numpy as jnp
import pytest
from process_control.chemistry.reactive_absorption import (
    co2_diffusivity_m2_per_s,
    co2_hydroxide_rate_constant_m3_per_mol_s,
    enhancement_factor,
    hatta_number,
)


class TestEnhancementFactor:
    @pytest.mark.parametrize("ha", [0.0, 1e-8, 1e-3])
    def test_slow_reaction_leaves_physical_absorption_unenhanced(self, ha: float):
        """Ha -> 0 gives E -> 1."""
        assert float(enhancement_factor(ha)) == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("ha", [5.0, 20.0, 100.0])
    def test_fast_reaction_enhancement_approaches_the_hatta_number(self, ha: float):
        """Large Ha gives E ~ Ha, the reaction-in-film limit."""
        assert float(enhancement_factor(ha)) == pytest.approx(ha, rel=1e-3)

    def test_enhancement_is_continuous_across_the_small_hatta_branch(self):
        """The series branch and the closed form agree where they meet."""
        values = enhancement_factor(jnp.array([0.99e-4, 1.01e-4]))
        assert float(values[1] - values[0]) == pytest.approx(0.0, abs=1e-8)


class TestCo2Properties:
    def test_rate_constant_matches_the_published_value_at_25c(self):
        """Pohorecki & Moniuk give about 8.3e3 L/(mol s) at 298 K."""
        assert float(co2_hydroxide_rate_constant_m3_per_mol_s(298.15)) * 1000.0 == pytest.approx(8.3e3, rel=0.05)

    def test_rate_constant_and_diffusivity_rise_with_temperature(self):
        """Both are Arrhenius-like in T."""
        assert float(co2_hydroxide_rate_constant_m3_per_mol_s(308.15)) > float(co2_hydroxide_rate_constant_m3_per_mol_s(288.15))
        assert float(co2_diffusivity_m2_per_s(308.15)) > float(co2_diffusivity_m2_per_s(288.15))

    def test_diffusivity_matches_the_published_value_at_25c(self):
        """Versteeg & van Swaaij give about 1.9e-9 m2/s at 298 K."""
        assert float(co2_diffusivity_m2_per_s(298.15)) == pytest.approx(1.92e-9, rel=0.05)

    def test_hatta_number_scales_with_the_square_root_of_reagent(self):
        """Quadrupling [OH-] doubles Ha at fixed kL."""
        k2, d, kl = 8.3, 1.9e-9, 1e-4
        assert float(hatta_number(k2, 4.0, d, kl)) == pytest.approx(2.0 * float(hatta_number(k2, 1.0, d, kl)))
