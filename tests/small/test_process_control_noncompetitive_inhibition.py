import jax.numpy as jnp
from process_control.rate_laws.monod import monod
from process_control.rate_laws.noncompetitive_inhibition import noncompetitive_inhibition


class TestNoncompetitiveInhibition:
    def test_half_inhibition_and_limit(self):
        """The switching factor is one half at I=K and tends to zero at high inhibitor."""
        assert jnp.allclose(noncompetitive_inhibition(2.0, 2.0), 0.5)
        assert jnp.allclose(noncompetitive_inhibition(1e8, 2.0), 0.0, atol=1e-6)

    def test_equal_constants_make_the_factors_sum_to_one(self):
        """Monod saturation and complementary inhibition sum to one for equal constants."""
        substrate = jnp.array([0.0, 0.5, 2.0, 10.0])

        factors = monod(substrate, 2.0) + noncompetitive_inhibition(substrate, 2.0)

        assert jnp.allclose(factors, jnp.ones_like(substrate))
