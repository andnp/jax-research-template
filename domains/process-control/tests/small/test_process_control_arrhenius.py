import math

import jax.numpy as jnp
from process_control.temperature.arrhenius import arrhenius


class TestArrhenius:
    def test_reference_temperature_leaves_value_unchanged(self):
        """At the reference temperature, the activation-energy correction is the identity."""
        assert jnp.allclose(arrhenius(3.0, 8_000.0, 293.15, 293.15), 3.0)

    def test_activation_temperature_doubles_rate_over_ten_kelvin(self):
        """An activation temperature computed from the formula doubles the rate over 293.15–303.15 K."""
        reference_temperature_k = 293.15
        temperature_k = 303.15
        activation_temperature_k = math.log(2.0) / (1.0 / reference_temperature_k - 1.0 / temperature_k)

        assert jnp.allclose(arrhenius(1.0, activation_temperature_k, temperature_k, reference_temperature_k), 2.0)
