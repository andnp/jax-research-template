"""Tests for the column-scale Billet & Schultes (1999) film coefficients at the project plant."""

import jax
import jax.numpy as jnp
import pytest
from process_control.fluids.air_density import air_density
from process_control.fluids.air_viscosity import air_viscosity
from process_control.fluids.gas_diffusivity_fuller import (
    AIR_DIFFUSION_VOLUME,
    H2S_DIFFUSION_VOLUME,
    fuller_diffusivity_m2_per_s,
)
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s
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
from process_control.gas_transfer.packed_column import column_films

_GAS_M3_PER_H = 52120.0
_LIQUID_M3_PER_H = 132.0
_AREA_M2 = 6.59
_T_C = 14.6
_T_K = _T_C + 273.15
_PRESSURE_PA = 101325.0


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _plant_films(
    gas_m3_per_h: jax.Array | float = _GAS_M3_PER_H,
    liquid_m3_per_h: jax.Array | float = _LIQUID_M3_PER_H,
    d_liquid: jax.Array | float | None = None,
    d_gas: jax.Array | float | None = None,
):
    d_liquid = h2s_liquid_diffusivity_m2_per_s(_T_C) if d_liquid is None else d_liquid
    d_gas = _plant_gas_diffusivity() if d_gas is None else d_gas
    return column_films(
        gas_m3_per_h,
        liquid_m3_per_h,
        _AREA_M2,
        PLASTIC_PALL_50,
        _T_C,
        _T_C,
        _PRESSURE_PA,
        d_liquid,
        d_gas,
    )


def _plant_gas_diffusivity() -> jax.Array:
    return fuller_diffusivity_m2_per_s(_T_K, 1.0, 34.08, 28.96546, H2S_DIFFUSION_VOLUME, AIR_DIFFUSION_VOLUME)


def _hand_composed_chain():
    """Billet & Schultes chain assembled call by call, without going through column_films."""
    a = PLASTIC_PALL_50.specific_area_m2_per_m3
    void = PLASTIC_PALL_50.void_fraction
    u_v = _GAS_M3_PER_H / 3600.0 / _AREA_M2
    u_l = _LIQUID_M3_PER_H / 3600.0 / _AREA_M2
    rho_l = water_density(_T_C)
    nu_l = water_viscosity(_T_C) / rho_l
    rho_v = air_density(_PRESSURE_PA, _T_K)
    nu_v = air_viscosity(_T_K) / rho_v
    d_h = hydraulic_diameter(a, void)
    holdup = liquid_holdup(u_l, a, nu_l)
    wetted = wetted_area_ratio(u_l, d_h, a, nu_l, rho_l, water_surface_tension(_T_C))
    liquid_beta_a = liquid_side_beta_a(
        u_l, holdup, d_h, a, h2s_liquid_diffusivity_m2_per_s(_T_C), wetted, PLASTIC_PALL_50.c_l
    )
    gas_beta_a = gas_side_beta_a(
        u_v, holdup, d_h, a, void, _plant_gas_diffusivity(), nu_v, wetted, PLASTIC_PALL_50.c_v
    )
    return gas_beta_a, liquid_beta_a, a * wetted


class TestPlantConditions:
    def test_films_match_hand_composed_billet_schultes_chain(self):
        gas_beta_a, liquid_beta_a, area = _hand_composed_chain()
        films = _plant_films()
        assert float(films.gas_side_beta_a_per_s) == pytest.approx(float(gas_beta_a), rel=1e-6)
        assert float(films.liquid_side_beta_a_per_s) == pytest.approx(float(liquid_beta_a), rel=1e-6)
        assert float(films.interfacial_area_m2_per_m3) == pytest.approx(float(area), rel=1e-6)

    def test_gas_velocity_is_superficial_flow_over_area(self):
        assert float(_plant_films().gas_velocity_m_per_s) == pytest.approx(_GAS_M3_PER_H / 3600.0 / _AREA_M2)

    def test_film_coefficients_are_gas_and_liquid_beta_over_area(self):
        films = _plant_films()
        area = float(films.interfacial_area_m2_per_m3)
        assert float(films.gas_film_m_per_s) == pytest.approx(float(films.gas_side_beta_a_per_s) / area)
        assert float(films.liquid_film_m_per_s) == pytest.approx(float(films.liquid_side_beta_a_per_s) / area)


class TestPhysicalTrends:
    def test_gas_side_beta_a_rises_with_gas_flow(self):
        low = _plant_films(gas_m3_per_h=_GAS_M3_PER_H)
        high = _plant_films(gas_m3_per_h=2.0 * _GAS_M3_PER_H)
        assert float(high.gas_side_beta_a_per_s) > float(low.gas_side_beta_a_per_s)

    def test_liquid_side_beta_a_and_area_rise_with_liquid_flow(self):
        low = _plant_films(liquid_m3_per_h=_LIQUID_M3_PER_H)
        high = _plant_films(liquid_m3_per_h=2.0 * _LIQUID_M3_PER_H)
        assert float(high.liquid_side_beta_a_per_s) > float(low.liquid_side_beta_a_per_s)
        assert float(high.interfacial_area_m2_per_m3) > float(low.interfacial_area_m2_per_m3)

    def test_liquid_film_scales_with_square_root_of_liquid_diffusivity(self):
        d_liquid = h2s_liquid_diffusivity_m2_per_s(_T_C)
        base = _plant_films(d_liquid=d_liquid)
        quadrupled = _plant_films(d_liquid=4.0 * d_liquid)
        ratio = float(quadrupled.liquid_film_m_per_s) / float(base.liquid_film_m_per_s)
        assert ratio == pytest.approx(2.0, rel=1e-9)


class TestTransformations:
    def test_jit_over_gas_flow_matches_eager(self):
        gas_flows = jnp.array([26060.0, 52120.0, 78180.0])
        eager = [float(_plant_films(gas_m3_per_h=g).gas_side_beta_a_per_s) for g in gas_flows]

        def gas_side(gas_flow: jax.Array):
            return _plant_films(gas_m3_per_h=gas_flow).gas_side_beta_a_per_s

        jitted = jax.jit(gas_side)(gas_flows[1])
        assert float(jitted) == pytest.approx(eager[1], rel=1e-9)

    def test_vmap_over_gas_flow_matches_eager(self):
        gas_flows = jnp.array([26060.0, 52120.0, 78180.0])
        eager = jnp.array([float(_plant_films(gas_m3_per_h=g).gas_side_beta_a_per_s) for g in gas_flows])

        def gas_side(gas_flow: jax.Array):
            return _plant_films(gas_m3_per_h=gas_flow).gas_side_beta_a_per_s

        batched = jax.vmap(gas_side)(gas_flows)
        assert batched == pytest.approx(eager, rel=1e-9)
