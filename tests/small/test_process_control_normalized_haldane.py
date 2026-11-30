import math

import jax.numpy as jnp
from process_control.rate_laws.normalized_haldane import normalized_haldane, normalized_haldane_parameters


class TestNormalizedHaldane:
    def test_calibrated_oxygen_term_peaks_at_one(self):
        """The Guo and Vanrolleghem Table 4 constants peak at one near 0.632 mg O₂/L."""
        half_saturation = 11.40
        inhibition_constant = 0.035
        peak_substrate = math.sqrt(half_saturation * inhibition_constant)

        assert jnp.allclose(peak_substrate, 0.632, atol=0.001)
        assert jnp.allclose(normalized_haldane(peak_substrate, half_saturation, inhibition_constant), 1.0)

    def test_calibrated_term_is_nonnegative_and_positive_for_positive_substrate(self):
        """The calibrated denominator stays positive over representative nonnegative oxygen values."""
        half_saturation = 11.40
        inhibition_constant = 0.035
        eta = 1.0 - 2.0 * math.sqrt(half_saturation / inhibition_constant)
        denominator_discriminant = eta**2 - 4.0 * half_saturation / inhibition_constant
        substrate = jnp.array([0.0, 0.1, 0.3, 1.0, 10.0, 100.0])

        rates = normalized_haldane(substrate, half_saturation, inhibition_constant)

        assert denominator_discriminant < 0.0
        assert jnp.all(rates >= 0.0)
        assert jnp.all(rates[1:] > 0.0)

    def test_half_saturation_points_calibrate_to_one_half(self):
        """Equations 3–4 recover K_S and K_I for two concentrations where the term equals one half."""
        s1 = 12.0
        s2 = 0.5
        inhibition_constant = (math.sqrt(s1) - math.sqrt(s2)) ** 2
        half_saturation = s1 * s2 / inhibition_constant

        calibrated_ks, calibrated_ki = normalized_haldane_parameters(s1, s2)

        assert jnp.allclose(calibrated_ks, half_saturation)
        assert jnp.allclose(calibrated_ki, inhibition_constant)
        assert jnp.allclose(normalized_haldane(s1, calibrated_ks, calibrated_ki), 0.5)
        assert jnp.allclose(normalized_haldane(s2, calibrated_ks, calibrated_ki), 0.5)
