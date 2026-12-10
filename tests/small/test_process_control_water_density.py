"""Tests for the Kell (1975) air-free water density correlation."""

import jax.numpy as jnp
import pytest
from process_control.fluids.water_density import water_density


class TestKellReferenceValues:
    def test_density_at_four_celsius_is_near_its_maximum(self):
        """Kell's polynomial gives 999.97 kg/m³ at 4 °C, the density maximum of water."""
        assert float(water_density(4.0)) == pytest.approx(999.972, abs=0.01)

    def test_density_at_twenty_five_celsius_matches_kell(self):
        """Kell's polynomial gives 997.045 kg/m³ at 25 °C."""
        assert float(water_density(25.0)) == pytest.approx(997.045, abs=0.01)

    def test_density_at_zero_celsius_matches_the_constant_term(self):
        """At 0 °C the denominator is 1, so the density is the a0 coefficient 999.83952 kg/m³."""
        assert float(water_density(0.0)) == pytest.approx(999.83952, abs=1e-6)


class TestKellDensityBehaviour:
    def test_density_is_higher_just_above_and_below_four_celsius(self):
        """Density peaks at 4 °C, so it is lower on either side of that point."""
        assert float(water_density(4.0)) > float(water_density(3.0))
        assert float(water_density(4.0)) > float(water_density(5.0))

    def test_density_falls_monotonically_from_four_to_one_hundred_celsius(self):
        """Liquid water gets less dense as it warms across the 4-100 °C range."""
        temps = jnp.linspace(4.0, 100.0, 97)
        densities = water_density(temps)
        assert bool(jnp.all(jnp.diff(densities) < 0.0))

    def test_density_is_finite_and_positive_across_the_valid_range(self):
        """Density stays finite and positive over the 0-150 °C range the correlation covers."""
        densities = water_density(jnp.linspace(0.0, 150.0, 151))
        assert bool(jnp.all(jnp.isfinite(densities)))
        assert bool(jnp.all(densities > 0.0))
