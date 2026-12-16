"""Billet & Schultes (1999) packed-column mass transfer below the loading point.

Trans IChemE 77(A):498-504, doi:10.1205/026387699526520. Packing constants are Table 2a of the same paper.
Gravity is 9.80665 m/s² (exact), https://en.wikipedia.org/wiki/Standard_gravity.
"""

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation

GRAVITY_M_PER_S2 = 9.80665
_Scalar = jax.Array | float


@jax_dataclass
class Packing:
    specific_area_m2_per_m3: float | jax.Array
    void_fraction: float | jax.Array
    c_l: float | jax.Array
    c_v: float | jax.Array
    c_h: float | jax.Array


# Plastic Pall ring 50 mm
PLASTIC_PALL_50 = Packing(111.1, 0.919, 1.239, 0.368, 0.593)
# Plastic Pall ring 35 mm
PLASTIC_PALL_35 = Packing(151.1, 0.906, 0.856, 0.380, 0.718)
# Plastic Pall ring 25 mm
PLASTIC_PALL_25 = Packing(225.0, 0.887, 0.905, 0.446, 0.528)


def hydraulic_diameter(specific_area_m2_per_m3: _Scalar, void_fraction: _Scalar):
    """Hydraulic diameter d_h = 4 ε / a (m)."""
    return 4.0 * void_fraction / specific_area_m2_per_m3


def liquid_holdup(u_l_m_per_s: _Scalar, specific_area_m2_per_m3: _Scalar, kinematic_viscosity_l_m2_per_s: _Scalar):
    """Dimensionless liquid holdup h_L below the loading point, eq 11."""
    return (12.0 * kinematic_viscosity_l_m2_per_s * u_l_m_per_s * specific_area_m2_per_m3**2 / GRAVITY_M_PER_S2) ** (
        1.0 / 3.0
    )


def wetted_area_ratio(
    u_l_m_per_s: _Scalar,
    hydraulic_diameter_m: _Scalar,
    specific_area_m2_per_m3: _Scalar,
    kinematic_viscosity_l_m2_per_s: _Scalar,
    density_l_kg_per_m3: _Scalar,
    surface_tension_l_n_per_m: _Scalar,
):
    """Effective-to-geometric interfacial area ratio a_Ph/a, eq 9."""
    d_h = hydraulic_diameter_m
    u_l = u_l_m_per_s
    rho_l = density_l_kg_per_m3
    sigma_l = surface_tension_l_n_per_m
    reynolds_term = (u_l * d_h / kinematic_viscosity_l_m2_per_s) ** -0.2
    weber_term = (u_l**2 * rho_l * d_h / sigma_l) ** 0.75
    froude_term = (u_l**2 / (GRAVITY_M_PER_S2 * d_h)) ** -0.45
    return 1.5 * (specific_area_m2_per_m3 * d_h) ** -0.5 * reynolds_term * weber_term * froude_term


def liquid_film_velocity(u_l_m_per_s: _Scalar, holdup: _Scalar):
    """Mean liquid film velocity ū_L = u_L / h_L (m/s), eq 7."""
    return u_l_m_per_s / holdup


def liquid_side_beta_a(
    u_l_m_per_s: _Scalar,
    holdup: _Scalar,
    hydraulic_diameter_m: _Scalar,
    specific_area_m2_per_m3: _Scalar,
    diffusivity_l_m2_per_s: _Scalar,
    wetted_ratio: _Scalar,
    c_l: _Scalar,
):
    """Liquid-side β_L·a_Ph (1/s), eq 6."""
    u_bar = liquid_film_velocity(u_l_m_per_s, holdup)
    return (
        c_l
        * 12.0 ** (1.0 / 6.0)
        * jnp.sqrt(u_bar)
        * jnp.sqrt(diffusivity_l_m2_per_s / hydraulic_diameter_m)
        * specific_area_m2_per_m3
        * wetted_ratio
    )


def gas_side_beta_a(
    u_v_m_per_s: _Scalar,
    holdup: _Scalar,
    hydraulic_diameter_m: _Scalar,
    specific_area_m2_per_m3: _Scalar,
    void_fraction: _Scalar,
    diffusivity_v_m2_per_s: _Scalar,
    kinematic_viscosity_v_m2_per_s: _Scalar,
    wetted_ratio: _Scalar,
    c_v: _Scalar,
):
    """Gas-side β_V·a_Ph (1/s), eq 8."""
    a = specific_area_m2_per_m3
    nu_v = kinematic_viscosity_v_m2_per_s
    return (
        c_v
        * (void_fraction - holdup) ** -0.5
        * jnp.sqrt(a / hydraulic_diameter_m)
        * diffusivity_v_m2_per_s
        * (u_v_m_per_s / (a * nu_v)) ** 0.75
        * (nu_v / diffusivity_v_m2_per_s) ** (1.0 / 3.0)
        * a
        * wetted_ratio
    )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('R. Billet', 'M. Schultes'),
        year=1999,
        title='Prediction of mass transfer columns with dumped and arranged packings: Updated summary of the calculation method of Billet and Schultes',
        venue='Chemical Engineering Research and Design 77(6), 498–504',
        doi='10.1205/026387699526520',
    ),
)
