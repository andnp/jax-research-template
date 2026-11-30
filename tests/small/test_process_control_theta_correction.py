import jax
import jax.numpy as jnp
from process_control.temperature.theta_correction import theta_correction


class TestThetaCorrection:
    def test_reference_temperature_leaves_value_unchanged(self):
        """At the reference temperature, the empirical correction is the identity."""
        assert jnp.allclose(theta_correction(0.5, 1.08, 15.0, 15.0), 0.5)

    def test_bsm1_lt_autotroph_rate_maps_fifteen_to_ten_degrees(self):
        """The BSM1_LT autotroph rate changes from 0.5 d⁻¹ at 15 °C to 0.3 d⁻¹ at 10 °C."""
        theta = (0.5 / 0.3) ** (1 / 5)

        assert jnp.allclose(theta_correction(0.5, theta, 10.0, 15.0), 0.3)

    def test_broadcasts_across_temperatures(self):
        """A temperature vector produces one corrected value per temperature."""
        theta = (0.5 / 0.3) ** (1 / 5)
        temperatures = jnp.array([10.0, 15.0, 20.0])

        corrected = theta_correction(0.5, theta, temperatures, 15.0)

        assert jnp.allclose(corrected, jnp.array([0.3, 0.5, 0.5 * theta**5]))

    def test_accepts_a_traced_temperature_under_jit(self):
        """The correction remains compatible with a compiled temperature input."""
        theta = (0.5 / 0.3) ** (1 / 5)

        @jax.jit
        def corrected(temperature: jax.Array):
            return theta_correction(0.5, theta, temperature, 15.0)

        assert jnp.allclose(corrected(jnp.array(10.0)), 0.3)
