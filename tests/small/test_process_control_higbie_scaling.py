import jax.numpy as jnp
import pytest
from process_control.gas_transfer.diffusivity_foley_2010 import (
    N2O_DIFFUSIVITY_M2_PER_S_AT_20_C,
    O2_DIFFUSIVITY_M2_PER_S_AT_20_C,
)
from process_control.gas_transfer.higbie_scaling import scaled_kla


class TestHigbieKlaScaling:
    def test_equal_diffusivities_preserve_reference_kla(self):
        """A gas compared with itself has an exact unit scaling factor."""
        result = scaled_kla(jnp.array(4.0), jnp.array(1.98e-9), jnp.array(1.98e-9))

        assert float(result) == pytest.approx(4.0)

    def test_foley_nitrous_oxide_ratio_matches_the_diffusivity_square_root(self):
        """Foley's 20 °C diffusivities give kLa(N2O)/kLa(O2) near 0.964."""
        result = scaled_kla(
            jnp.array(1.0),
            jnp.array(N2O_DIFFUSIVITY_M2_PER_S_AT_20_C),
            jnp.array(O2_DIFFUSIVITY_M2_PER_S_AT_20_C),
        )

        assert float(result) == pytest.approx(0.964, abs=0.001)

    def test_diffusivity_arrays_broadcast_over_reference_kla(self):
        """A gas diffusivity batch scales each reference reactor kLa by broadcasting."""
        result = scaled_kla(jnp.array([2.0, 3.0]), jnp.array([4.0e-9]), jnp.array(1.0e-9))

        assert result.shape == (2,)
        assert jnp.allclose(result, jnp.array([4.0, 6.0]))
