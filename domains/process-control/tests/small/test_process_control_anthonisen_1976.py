import jax.numpy as jnp
import pytest
from process_control.chemistry.constants.anthonisen_1976 import (
    free_ammonia,
    free_nitrous_acid,
    log10_ka_ammonium,
    log10_ka_nitrous_acid,
)


class TestAnthonisenConstants:
    def test_twenty_celsius_acid_constants_match_printed_equations(self):
        """A2 and A4 give pKa values near 9.40 and 3.41 at 20 °C."""
        temperature_k = jnp.array(293.15)

        assert -float(log10_ka_ammonium(temperature_k)) == pytest.approx(9.40, abs=0.01)
        assert -float(log10_ka_nitrous_acid(temperature_k)) == pytest.approx(3.41, abs=0.01)

    def test_free_ammonia_at_ph_seven_matches_the_ionization_fraction(self):
        """At pH 7, about 0.39% of total ammonia is neutral NH3 on an N basis."""
        result = free_ammonia(jnp.array(10.0), jnp.array(7.0), jnp.array(293.15))

        assert float(result) == pytest.approx(0.039, abs=0.001)

    def test_neutral_species_approaches_the_analytical_total_at_extreme_ph(self):
        """High pH favors NH3 while low pH favors HNO2, without molecular-mass conversion."""
        temperature_k = jnp.array(293.15)

        ammonia = free_ammonia(jnp.array(12.0), jnp.array(14.0), temperature_k)
        nitrous_acid = free_nitrous_acid(jnp.array(8.0), jnp.array(-2.0), temperature_k)

        assert float(ammonia) == pytest.approx(12.0, rel=1e-4)
        assert float(nitrous_acid) == pytest.approx(8.0, rel=1e-4)

    def test_ammonia_neutral_fraction_increases_with_temperature(self):
        """The printed ammonium equilibrium makes free NH3 increase with temperature."""
        cold = free_ammonia(jnp.array(10.0), jnp.array(7.0), jnp.array(283.15))
        warm = free_ammonia(jnp.array(10.0), jnp.array(7.0), jnp.array(303.15))

        assert float(warm) > float(cold)
