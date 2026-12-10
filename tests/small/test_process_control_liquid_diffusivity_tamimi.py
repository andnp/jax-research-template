"""Tests for the Tamimi, Rinker & Sandall liquid-phase H2S diffusivity in water."""

import jax
import jax.numpy as jnp
import pytest
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s

_TABLE_1_H2S_298_K_M2_PER_S = 1.93e-9


class TestTamimiH2sDiffusivity:
    def test_value_at_298_k_is_within_experimental_error_of_table_1(self):
        """Table 1 reports 1.93e-5 cm²/s at 298 K; the paper's experimental error is 3%."""
        value = float(h2s_liquid_diffusivity_m2_per_s(298.0 - 273.15))
        assert value == pytest.approx(_TABLE_1_H2S_298_K_M2_PER_S, rel=0.03)

    def test_diffusivity_increases_monotonically_from_0_to_95_c(self):
        """Liquid diffusivity rises with temperature, including the extrapolation below the 20 C data."""
        temps_c = jnp.linspace(0.0, 95.0, 96)
        values = h2s_liquid_diffusivity_m2_per_s(temps_c)
        assert bool(jnp.all(jnp.diff(values) > 0.0))

    def test_jit_compiled_call_matches_eager_call(self):
        """Calling under jax.jit gives the same value as calling eagerly."""
        eager = h2s_liquid_diffusivity_m2_per_s(25.0)
        jitted = jax.jit(h2s_liquid_diffusivity_m2_per_s)(25.0)
        assert float(jitted) == pytest.approx(float(eager), rel=1e-6)
