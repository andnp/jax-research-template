"""Liquid-phase ionic and oxidant diffusivities for H2S enhancement, in m²/s.

OH⁻ and H⁺ are free ions, D = RT·λ/F² (Biard & Couvert 2013, Chem. Eng. J. 222:444-453,
https://doi.org/10.1016/j.cej.2013.02.071, eq 47): in liquor carrying an excess of salt, as scrubber liquor does,
the H⁺ and OH⁻ crossing the film diffuse as free ions (their section 3.1). The limiting conductances and their
viscosity temperature factor are Azizi et al. (2014), Environ. Technol., https://doi.org/10.1080/09593330.2014.931470,
Table A.2, after Roustan (2003).
CO3²⁻ and HCO3⁻ use Zeebe (2011), Geochim. Cosmochim. Acta 75:2483-2498, https://doi.org/10.1016/j.gca.2011.02.010,
Table 2. Dissolved CO2 (Azizi's "H2CO3") uses Versteeg & van Swaaij in chemistry/reactive_absorption.py.
ClO⁻ and ClOH use Chao (1968), as transcribed in Vilmain et al. (2014), Chem. Eng. Res. Des. 92(2):191-204,
https://doi.org/10.1016/j.cherd.2013.07.015, Table A.1.
"""

import jax
import jax.numpy as jnp
from process_control.citations import Citation
from process_control.fluids.water_viscosity import water_viscosity

_FARADAY = 96500.0
_GAS_CONSTANT = 8.314


def _conductance_temperature_factor(temp_k: jax.Array | float) -> jax.Array:
    """Dimensionless conductance temperature factor t = T / (331e3 · mu_L)."""
    return temp_k / (331e3 * water_viscosity(temp_k - 273.15))


def hydroxide_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """Free OH⁻ diffusivity (m²/s) from temperature (K)."""
    t = _conductance_temperature_factor(temp_k)
    return _GAS_CONSTANT * temp_k * 1e-4 / _FARADAY**2 * 197.6 * t


def hydrogen_ion_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """Free H⁺ diffusivity (m²/s) from temperature (K)."""
    t = _conductance_temperature_factor(temp_k)
    return _GAS_CONSTANT * temp_k * 1e-4 / _FARADAY**2 * 349.8 * t


def _zeebe_diffusivity_m2_per_s(
    temp_k: jax.Array | float, d0_m2_per_s: float, t_s_k: float, exponent: float
) -> jax.Array:
    """Zeebe eq 12, D0 · (T/T_s − 1)^γ (m²/s)."""
    return d0_m2_per_s * (temp_k / t_s_k - 1.0) ** exponent


def carbonate_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """CO3²⁻ diffusivity (m²/s) from temperature (K)."""
    return _zeebe_diffusivity_m2_per_s(temp_k, 5.4468e-9, 210.2646, 2.1929)


def bicarbonate_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """HCO3⁻ diffusivity (m²/s) from temperature (K)."""
    return _zeebe_diffusivity_m2_per_s(temp_k, 7.0158e-9, 204.0282, 2.3942)


def hypochlorite_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """ClO⁻ diffusivity (m²/s) from temperature (K)."""
    return jnp.power(10.0, -5.40 - 1060.0 / temp_k)


def hypochlorous_acid_diffusivity_m2_per_s(temp_k: jax.Array | float) -> jax.Array:
    """ClOH diffusivity (m²/s) from temperature (K)."""
    return jnp.power(10.0, -5.72 - 945.0 / temp_k)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Pierre-François Biard', 'Annabelle Couvert'),
        year=2013,
        title='Overview of mass transfer enhancement factor determination for acidic and basic compounds absorption in water',
        venue='Chemical Engineering Journal',
        doi='10.1016/j.cej.2013.02.071',
        note='Eq. 47, ionic diffusivity from limiting ionic conductance.',
    ),
    Citation(
        authors=('M. Azizi', 'P.-F. Biard', 'A. Couvert', 'M. Ben Amor'),
        year=2014,
        title='',
        venue='Environmental Technology',
        doi='10.1080/09593330.2014.931470',
        note='Table A.2 limiting conductances and viscosity temperature factor, after Roustan (2003).',
    ),
    Citation(
        authors=('Zeebe',),
        year=2011,
        title='',
        venue='Geochimica et Cosmochimica Acta',
        doi='10.1016/j.gca.2011.02.010',
        note='Table 2 diffusivities for carbonate and bicarbonate ions.',
    ),
    Citation(
        authors=('J.-B. Vilmain', 'V. Courousse', 'P.-F. Biard', 'M. Azizi', 'A. Couvert'),
        year=2014,
        title='',
        venue='Chemical Engineering Research and Design',
        doi='10.1016/j.cherd.2013.07.015',
        note='Table A.1 transcribes Chao (1968) diffusivities used for chlorine species.',
    ),
)
