"""Tests for the ideal-gas dry air density."""

import jax.numpy as jnp
import pytest
from process_control.fluids.air_density import air_density


class TestIdealGasAirDensity:
    def test_density_at_standard_pressure_and_zero_celsius_is_about_one_point_two_nine(self):
        """Dry air at 101325 Pa and 273.15 K has density 1.2923 kg/m³ from the ideal-gas law with M = 28.96546 g/mol."""
        assert float(air_density(101325.0, 273.15)) == pytest.approx(1.2923, rel=1e-4)

    def test_density_at_twenty_five_celsius_is_about_one_point_one_eight(self):
        """Dry air at 101325 Pa and 298.15 K has density 1.1839 kg/m³ from the ideal-gas law."""
        assert float(air_density(101325.0, 298.15)) == pytest.approx(1.1839, rel=1e-4)


class TestAirDensityBehaviour:
    def test_density_is_proportional_to_pressure(self):
        """Doubling the pressure at fixed temperature doubles the density."""
        base = air_density(101325.0, 298.15)
        assert float(air_density(2.0 * 101325.0, 298.15)) == pytest.approx(2.0 * float(base), rel=1e-9)

    def test_density_is_inversely_proportional_to_temperature(self):
        """Doubling the absolute temperature at fixed pressure halves the density."""
        base = air_density(101325.0, 298.15)
        assert float(air_density(101325.0, 2.0 * 298.15)) == pytest.approx(0.5 * float(base), rel=1e-9)

    def test_density_is_finite_and_positive_over_column_conditions(self):
        """Density stays finite and positive across 0-60 °C and 0.5-2 atm."""
        pressures = jnp.linspace(0.5 * 101325.0, 2.0 * 101325.0, 8)
        temps = jnp.linspace(273.15, 333.15, 8)
        densities = air_density(pressures[:, None], temps[None, :])
        assert bool(jnp.all(jnp.isfinite(densities)))
        assert bool(jnp.all(densities > 0.0))
