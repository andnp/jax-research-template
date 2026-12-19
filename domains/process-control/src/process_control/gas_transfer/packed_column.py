"""Column-scale film coefficients from Billet & Schultes (1999), Trans IChemE 77(A):498-504, doi:10.1205/026387699526520.

Superficial velocities come from the column flows and area; liquid and gas properties come from the
water and air correlations at their column temperatures, and the solute diffusivities are supplied by the caller.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control.citations import Citation
from process_control.fluids.air_density import air_density
from process_control.fluids.air_viscosity import air_viscosity
from process_control.fluids.water_density import water_density
from process_control.fluids.water_surface_tension import water_surface_tension
from process_control.fluids.water_viscosity import water_viscosity
from process_control.gas_transfer.billet_schultes_1999 import (
    Packing,
    gas_side_beta_a,
    hydraulic_diameter,
    liquid_holdup,
    liquid_side_beta_a,
    wetted_area_ratio,
)
from process_control.unit_registry import SECONDS_PER_HOUR

_KELVIN_OFFSET = 273.15
_Scalar = jax.Array | float


class ColumnFilms(NamedTuple):
    gas_velocity_m_per_s: jax.Array
    gas_side_beta_a_per_s: jax.Array
    liquid_side_beta_a_per_s: jax.Array
    interfacial_area_m2_per_m3: jax.Array

    @property
    def gas_film_m_per_s(self):
        """Gas-side film coefficient β_V (m/s)."""
        return self.gas_side_beta_a_per_s / self.interfacial_area_m2_per_m3

    @property
    def liquid_film_m_per_s(self):
        """Liquid-side film coefficient β_L (m/s)."""
        return self.liquid_side_beta_a_per_s / self.interfacial_area_m2_per_m3


def column_films(
    gas_flow_m3_per_h: _Scalar,
    liquid_flow_m3_per_h: _Scalar,
    column_area_m2: _Scalar,
    packing: Packing,
    liquid_temperature_c: _Scalar,
    gas_temperature_c: _Scalar,
    pressure_pa: _Scalar,
    liquid_diffusivity_m2_per_s: _Scalar,
    gas_diffusivity_m2_per_s: _Scalar,
) -> ColumnFilms:
    """Column film coefficients and effective interfacial area for one solute.

    Flows arrive in m3/h and become superficial velocities in m/s; the interfacial area returns in m2/m3.
    """
    u_v = jnp.asarray(gas_flow_m3_per_h / SECONDS_PER_HOUR / column_area_m2)
    u_l = liquid_flow_m3_per_h / SECONDS_PER_HOUR / column_area_m2
    rho_l = water_density(liquid_temperature_c)
    nu_l = water_viscosity(liquid_temperature_c) / rho_l
    sigma_l = water_surface_tension(liquid_temperature_c)
    gas_temperature_k = gas_temperature_c + _KELVIN_OFFSET
    rho_v = air_density(pressure_pa, gas_temperature_k)
    nu_v = air_viscosity(gas_temperature_k) / rho_v

    a = packing.specific_area_m2_per_m3
    void_fraction = packing.void_fraction
    d_h = hydraulic_diameter(a, void_fraction)
    holdup = liquid_holdup(u_l, a, nu_l)
    wetted = wetted_area_ratio(u_l, d_h, a, nu_l, rho_l, sigma_l)
    liquid_beta_a = liquid_side_beta_a(u_l, holdup, d_h, a, liquid_diffusivity_m2_per_s, wetted, packing.c_l)
    gas_beta_a = gas_side_beta_a(
        u_v, holdup, d_h, a, void_fraction, gas_diffusivity_m2_per_s, nu_v, wetted, packing.c_v
    )
    return ColumnFilms(u_v, gas_beta_a, liquid_beta_a, jnp.asarray(a * wetted))

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('R. Billet', 'M. Schultes'),
        year=1999,
        title='Prediction of mass transfer columns with dumped and arranged packings: Updated summary of the calculation method of Billet and Schultes',
        venue='Chemical Engineering Research and Design 77(6), 498–504',
        doi='10.1205/026387699526520',
    ),
)
