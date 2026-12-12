"""Tests for the Fuller-Schettler-Giddings binary gas diffusivity."""

import jax
import jax.numpy as jnp
import pytest
from process_control.fluids.gas_diffusivity_fuller import fuller_diffusivity_m2_per_s

_H2S_MOLAR_MASS = 34.08
_AIR_MOLAR_MASS = 28.96546
_H2S_DIFFUSION_VOLUME = 2 * 1.98 + 17.0
_AIR_DIFFUSION_VOLUME = 20.1


def _h2s_in_air(temp_k: jax.Array | float, pressure_atm: jax.Array | float):
    return fuller_diffusivity_m2_per_s(
        temp_k,
        pressure_atm,
        _H2S_MOLAR_MASS,
        _AIR_MOLAR_MASS,
        _H2S_DIFFUSION_VOLUME,
        _AIR_DIFFUSION_VOLUME,
    )


class TestFullerHandComputation:
    def test_h2s_in_air_at_298_15_k_and_one_atmosphere_matches_hand_computation(self):
        """Fuller's formula at 298.15 K and 1 atm: 1.00e-3 T^1.75 (1/34.08 + 1/28.96546)^0.5 / (20.96^(1/3) + 20.1^(1/3))^2 gives 0.180283 cm²/s."""
        expected_cm2_per_s = (
            1.00e-3
            * 298.15**1.75
            * (1.0 / 34.08 + 1.0 / 28.96546) ** 0.5
            / (1.0 * ((2 * 1.98 + 17.0) ** (1.0 / 3.0) + 20.1 ** (1.0 / 3.0)) ** 2)
        )
        assert float(_h2s_in_air(298.15, 1.0)) == pytest.approx(expected_cm2_per_s * 1e-4, rel=1e-9)


class TestFullerBehaviour:
    def test_diffusivity_scales_as_temperature_to_three_halves_power(self):
        """Doubling the absolute temperature multiplies the diffusivity by 2^1.75."""
        base = _h2s_in_air(298.15, 1.0)
        assert float(_h2s_in_air(2.0 * 298.15, 1.0) / base) == pytest.approx(2.0**1.75, rel=1e-9)

    def test_diffusivity_is_inversely_proportional_to_pressure(self):
        """Doubling the pressure halves the diffusivity."""
        base = _h2s_in_air(298.15, 1.0)
        assert float(_h2s_in_air(298.15, 2.0) / base) == pytest.approx(0.5, rel=1e-9)

    def test_diffusivity_is_finite_and_positive_over_column_conditions(self):
        """H2S-air diffusivity stays finite and positive across 273-333 K and 0.5-2 atm."""
        temps = jnp.linspace(273.15, 333.15, 7)
        pressures = jnp.linspace(0.5, 2.0, 7)
        values = _h2s_in_air(temps[:, None], pressures[None, :])
        assert bool(jnp.all(jnp.isfinite(values)))
        assert bool(jnp.all(values > 0.0))
