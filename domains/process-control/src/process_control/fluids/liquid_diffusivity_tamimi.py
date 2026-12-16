"""Liquid-phase diffusivity of H2S in water, Tamimi, Rinker & Sandall (1994), J. Chem. Eng. Data 39(2):330-332, https://doi.org/10.1021/je00014a031."""

import jax
import numpy as np
from process_control.citations import Citation
from process_control.fluids.water_viscosity import water_viscosity

# Table 1, measured at 293-368 K; colder liquor is extrapolated through the viscosity term.
_TEMP_K = np.array([293.0, 298.0, 303.0, 313.0, 333.0, 353.0, 368.0])
_H2S_M2_PER_S = np.array([1.75, 1.93, 2.07, 2.55, 3.87, 4.62, 5.49]) * 1e-9
_VISCOSITY_EXPONENT = 0.725


def _relative_least_squares_k() -> float:
    """K of D = K T / mu^n (mu in mPa·s, D in m²/s) minimising the relative error over Table 1."""
    mu_mpa_s = np.array([float(water_viscosity(t - 273.15)) * 1e3 for t in _TEMP_K])
    x = _TEMP_K / mu_mpa_s**_VISCOSITY_EXPONENT
    return float(np.sum(x / _H2S_M2_PER_S) / np.sum(x**2 / _H2S_M2_PER_S**2))


# The printed H2S constant (22.4e-10) is ~27x below the paper's own Table 1, consistent with an unstated
# viscosity unit, so K is refit from Table 1 with the paper's exponent instead of using the printed one.
_K = _relative_least_squares_k()


def h2s_liquid_diffusivity_m2_per_s(temp_c: jax.Array | float) -> jax.Array:
    """Liquid-phase H2S diffusivity in water (m²/s) from temperature (°C)."""
    mu_mpa_s = water_viscosity(temp_c) * 1e3
    return _K * (temp_c + 273.15) / mu_mpa_s**_VISCOSITY_EXPONENT

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('A. Tamimi', 'E. B. Rinker', 'O. C. Sandall'),
        year=1994,
        title='Diffusion Coefficients for H2S, CO2 and N2O in Water over the Temperature Range 293–368 K',
        venue='Journal of Chemical and Engineering Data 39, 330–332',
        doi='10.1021/je00014a031',
    ),
)
