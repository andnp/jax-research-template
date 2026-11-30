import math

import jax.numpy as jnp
from process_control.rate_laws.andrews import andrews


class TestAndrews:
    def test_peak_is_at_geometric_mean_with_the_formula_value(self):
        """The maximum is at sqrt(K·KI) and equals 1/(1 + 2√(K/KI))."""
        half_saturation = 2.0
        inhibition_constant = 8.0
        peak_substrate = math.sqrt(half_saturation * inhibition_constant)
        peak_value = 1.0 / (1.0 + 2.0 * math.sqrt(half_saturation / inhibition_constant))

        assert jnp.allclose(andrews(peak_substrate, half_saturation, inhibition_constant), peak_value)
        assert andrews(peak_substrate + 1.0, half_saturation, inhibition_constant) < peak_value

    def test_large_inhibition_constant_approaches_monod(self):
        """As KI grows, the substrate inhibition term vanishes and the rate approaches Monod saturation."""
        substrate = 3.0
        half_saturation = 2.0
        expected_monod = substrate / (half_saturation + substrate)

        assert jnp.allclose(andrews(substrate, half_saturation, 1e12), expected_monod, atol=1e-6)
