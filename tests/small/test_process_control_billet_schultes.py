"""Tests for the Billet & Schultes (1999) packed-column mass transfer correlations."""

import jax
import jax.numpy as jnp
import pytest
from process_control.fluids.air_density import air_density
from process_control.fluids.air_viscosity import air_viscosity
from process_control.fluids.water_density import water_density
from process_control.fluids.water_surface_tension import water_surface_tension
from process_control.fluids.water_viscosity import water_viscosity
from process_control.gas_transfer.billet_schultes_1999 import (
    PLASTIC_PALL_50,
    gas_side_beta_a,
    hydraulic_diameter,
    liquid_holdup,
    liquid_side_beta_a,
    wetted_area_ratio,
)

_D_LIQUID_TEST_M2_PER_S = 2.0e-9
_D_GAS_TEST_M2_PER_S = 1.5e-5
_Load = jax.Array | float


def _water_nu_m2_per_s():
    return water_viscosity(25.0) / water_density(25.0)


def _air_nu_m2_per_s():
    return air_viscosity(298.15) / air_density(101325.0, 298.15)


def _holdup_and_wetted_ratio(u_l_m_per_s: _Load):
    a = PLASTIC_PALL_50.specific_area_m2_per_m3
    d_h = hydraulic_diameter(a, PLASTIC_PALL_50.void_fraction)
    holdup = liquid_holdup(u_l_m_per_s, a, _water_nu_m2_per_s())
    wetted = wetted_area_ratio(
        u_l_m_per_s,
        d_h,
        a,
        _water_nu_m2_per_s(),
        water_density(25.0),
        water_surface_tension(25.0),
    )
    return holdup, wetted


def _liquid_beta_a(u_l_m_per_s: _Load):
    holdup, wetted = _holdup_and_wetted_ratio(u_l_m_per_s)
    a = PLASTIC_PALL_50.specific_area_m2_per_m3
    d_h = hydraulic_diameter(a, PLASTIC_PALL_50.void_fraction)
    return liquid_side_beta_a(u_l_m_per_s, holdup, d_h, a, _D_LIQUID_TEST_M2_PER_S, wetted, PLASTIC_PALL_50.c_l)


def _gas_beta_a(u_v_m_per_s: _Load, u_l_m_per_s: _Load = 20.0 / 3600.0):
    holdup, wetted = _holdup_and_wetted_ratio(u_l_m_per_s)
    a = PLASTIC_PALL_50.specific_area_m2_per_m3
    d_h = hydraulic_diameter(a, PLASTIC_PALL_50.void_fraction)
    return gas_side_beta_a(
        u_v_m_per_s,
        holdup,
        d_h,
        a,
        PLASTIC_PALL_50.void_fraction,
        _D_GAS_TEST_M2_PER_S,
        _air_nu_m2_per_s(),
        wetted,
        PLASTIC_PALL_50.c_v,
    )


class TestHydraulicDiameter:
    def test_hydraulic_diameter_is_four_void_fraction_over_area(self):
        """d_h = 4 ε / a for plastic Pall 50 mm gives about 0.0331 m."""
        a = PLASTIC_PALL_50.specific_area_m2_per_m3
        assert float(hydraulic_diameter(a, PLASTIC_PALL_50.void_fraction)) == pytest.approx(4.0 * 0.919 / 111.1)


class TestLiquidHoldup:
    def test_holdup_at_twenty_metres_per_hour_is_in_column_range(self):
        """Plastic Pall 50 mm with water at 25 °C and u_L = 20 m/h gives h_L between 0.02 and 0.06."""
        holdup, _ = _holdup_and_wetted_ratio(20.0 / 3600.0)
        assert 0.02 < float(holdup) < 0.06

    def test_holdup_grows_as_one_third_power_of_liquid_load(self):
        """Doubling the liquid velocity multiplies the holdup by 2^(1/3)."""
        low, _ = _holdup_and_wetted_ratio(10.0 / 3600.0)
        high, _ = _holdup_and_wetted_ratio(20.0 / 3600.0)
        assert float(high / low) == pytest.approx(2.0 ** (1.0 / 3.0), rel=1e-6)


class TestMassTransferScaling:
    def test_liquid_side_beta_a_scales_with_liquid_load_power(self):
        """Doubling u_L scales β_L·a_Ph by 2^(11/15), from holdup, film velocity and a_Ph/a exponents."""
        ratio = float(_liquid_beta_a(20.0 / 3600.0) / _liquid_beta_a(10.0 / 3600.0))
        assert ratio == pytest.approx(2.0 ** (11.0 / 15.0), rel=1e-6)

    def test_gas_side_beta_a_scales_as_gas_velocity_to_three_quarters(self):
        """Doubling u_V scales β_V·a_Ph by 2^0.75 at fixed liquid load."""
        ratio = float(_gas_beta_a(1.0) / _gas_beta_a(0.5))
        assert ratio == pytest.approx(2.0**0.75, rel=1e-6)


class TestFiniteOutputsAcrossLoadRange:
    def test_liquid_side_outputs_are_finite_and_positive_for_five_to_sixty_metres_per_hour(self):
        """Holdup, a_Ph/a and β_L·a_Ph stay finite and positive over u_L 5-60 m/h."""
        u_l = jnp.linspace(5.0, 60.0, 56) / 3600.0
        holdup, wetted = _holdup_and_wetted_ratio(u_l)
        beta = _liquid_beta_a(u_l)
        for values in (holdup, wetted, beta):
            assert bool(jnp.all(jnp.isfinite(values)))
            assert bool(jnp.all(values > 0.0))

    def test_gas_side_outputs_are_finite_and_positive_for_point_three_to_two_metres_per_second(self):
        """β_V·a_Ph stays finite and positive over u_V 0.3-2 m/s."""
        beta = _gas_beta_a(jnp.linspace(0.3, 2.0, 35))
        assert bool(jnp.all(jnp.isfinite(beta)))
        assert bool(jnp.all(beta > 0.0))
