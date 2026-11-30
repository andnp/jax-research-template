import math

import jax.numpy as jnp
from process_control.temperature.ratkowsky import ratkowsky


class TestRatkowsky:
    def test_twenty_degree_rates_match_hiatt_and_grady_tables(self):
        """Heterotroph and AOB rates reproduce the rounded 20 °C values.

        NOB follows the Table 3 formula and gives about 0.795, not 0.78.
        """
        heterotroph = (0.0625 * (20.0 + 20.0) * (1.0 - math.exp(0.30 * (20.0 - 50.0)))) ** 2
        aob = (0.0255 * (20.0 + 15.0) * (1.0 - math.exp(0.15 * (20.0 - 50.0)))) ** 2
        nob = (0.0235 * (20.0 + 25.0) * (1.0 - math.exp(0.05 * (20.0 - 57.0)))) ** 2

        assert jnp.allclose(ratkowsky(20.0, -20.0, 50.0, 0.0625, 0.30), heterotroph)
        assert jnp.allclose(ratkowsky(20.0, -15.0, 50.0, 0.0255, 0.15), aob)
        assert jnp.isclose(heterotroph, 6.25, rtol=0.0, atol=0.005)
        assert jnp.isclose(aob, 0.78, rtol=0.0, atol=0.005)
        assert jnp.allclose(ratkowsky(20.0, -25.0, 57.0, 0.0235, 0.05), nob)
        assert not jnp.isclose(nob, 0.78, rtol=0.0, atol=0.005)

    def test_nob_outgrows_aob_at_fifteen_degrees(self):
        """The source formula gives NOB ≈ 0.680 d⁻¹ and AOB ≈ 0.579 d⁻¹.

        At 15 °C, NOB outgrows AOB.
        """
        aob = (0.0255 * (15.0 + 15.0) * (1.0 - math.exp(0.15 * (15.0 - 50.0)))) ** 2
        nob = (0.0235 * (15.0 + 25.0) * (1.0 - math.exp(0.05 * (15.0 - 57.0)))) ** 2

        assert jnp.allclose(ratkowsky(15.0, -25.0, 57.0, 0.0235, 0.05), nob)
        assert jnp.allclose(ratkowsky(15.0, -15.0, 50.0, 0.0255, 0.15), aob)
        assert nob > aob

    def test_growth_is_zero_outside_the_temperature_bounds(self):
        """The model returns zero at and beyond both fitted temperature limits.

        The growth interval is open at each bound.
        """
        temperatures = jnp.array([-21.0, -20.0, 50.0, 51.0])

        rates = ratkowsky(temperatures, -20.0, 50.0, 0.0625, 0.30)

        assert jnp.allclose(rates, jnp.zeros_like(temperatures))
