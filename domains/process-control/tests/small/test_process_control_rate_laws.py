import jax.numpy as jnp
from process_control.rate_laws.monod import monod


class TestMonod:
    def test_half_saturation_and_limits(self):
        """Monod is one half at its constant, zero at zero substrate, and tends to one."""
        assert jnp.allclose(monod(2.0, 2.0), 0.5)
        assert jnp.allclose(monod(0.0, 2.0), 0.0)
        assert jnp.allclose(monod(1e8, 2.0), 1.0, atol=1e-6)
