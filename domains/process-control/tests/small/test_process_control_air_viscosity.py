"""Tests for the Sutherland-law air viscosity correlation."""

import jax.numpy as jnp
import pytest
from process_control.fluids.air_viscosity import air_viscosity


class TestSutherlandReferenceValues:
    def test_viscosity_at_reference_temperature_is_the_reference_value(self):
        """Sutherland's law gives mu_ref = 1.716e-5 Pa·s at 273.15 K."""
        assert float(air_viscosity(273.15)) == pytest.approx(1.716e-5, rel=1e-9)

    def test_viscosity_at_twenty_five_celsius_is_about_one_point_eight_five_e_minus_five(self):
        """Air viscosity at 25 °C is about 1.85e-5 Pa·s."""
        assert float(air_viscosity(298.15)) == pytest.approx(1.85e-5, rel=0.01)


class TestSutherlandBehaviour:
    def test_viscosity_increases_with_temperature(self):
        """Gas viscosity rises with temperature, unlike liquid viscosity."""
        temps = jnp.linspace(250.0, 450.0, 50)
        viscosities = air_viscosity(temps)
        assert bool(jnp.all(jnp.diff(viscosities) > 0.0))

    def test_viscosity_is_finite_and_positive_over_atmospheric_range(self):
        """Viscosity is finite and positive over 250-450 K."""
        viscosities = air_viscosity(jnp.linspace(250.0, 450.0, 50))
        assert bool(jnp.all(jnp.isfinite(viscosities)))
        assert bool(jnp.all(viscosities > 0.0))
