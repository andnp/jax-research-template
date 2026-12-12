"""Tests for the IAPWS R1-76(2014) water surface tension correlation."""

import jax.numpy as jnp
import pytest
from process_control.fluids.water_surface_tension import water_surface_tension


class TestIapwsReferenceValues:
    def test_surface_tension_at_twenty_five_celsius_matches_iapws_table(self):
        """IAPWS R1-76(2014) Table 1 gives 71.97 mN/m at 25 °C from the interpolating equation."""
        assert float(water_surface_tension(25.0)) == pytest.approx(71.97e-3, abs=5e-6)

    def test_surface_tension_at_triple_point_matches_iapws_table(self):
        """IAPWS R1-76(2014) Table 1 gives 75.65 mN/m at 0.01 °C from the interpolating equation."""
        assert float(water_surface_tension(0.01)) == pytest.approx(75.65e-3, abs=5e-6)

    def test_surface_tension_at_fifty_celsius_matches_iapws_table(self):
        """IAPWS R1-76(2014) Table 1 gives 67.94 mN/m at 50 °C from the interpolating equation."""
        assert float(water_surface_tension(50.0)) == pytest.approx(67.94e-3, abs=5e-6)


class TestSurfaceTensionBehaviour:
    def test_surface_tension_vanishes_at_the_critical_point(self):
        """The correlation's reduced temperature is zero at Tc = 647.096 K, so tension goes to zero."""
        assert float(water_surface_tension(647.096 - 273.15)) == pytest.approx(0.0, abs=1e-9)

    def test_surface_tension_falls_monotonically_from_triple_point_to_critical(self):
        """Surface tension decreases as water approaches its critical temperature."""
        temps = jnp.linspace(0.01, 373.0, 200)
        tensions = water_surface_tension(temps)
        assert bool(jnp.all(jnp.diff(tensions) < 0.0))

    def test_surface_tension_is_finite_and_positive_below_critical(self):
        """Tension is finite and positive on the triple-point-to-critical range."""
        tensions = water_surface_tension(jnp.linspace(0.01, 373.0, 50))
        assert bool(jnp.all(jnp.isfinite(tensions)))
        assert bool(jnp.all(tensions > 0.0))
