"""Dry air density from the ideal gas law, rho = P M / (R T).

M = 28.96546 g/mol (dry air) and R = 8.314472 J/(mol·K), per the CIPM-2007 air formula, https://www.nist.gov/sites/default/files/documents/calibrations/CIPM-2007.pdf.
"""

import jax

_AIR_MOLAR_MASS_KG_PER_MOL = 28.96546e-3
_GAS_CONSTANT_J_PER_MOL_K = 8.314472


def air_density(pressure_pa: jax.Array | float, temp_k: jax.Array | float):
    """Dry air density (kg/m³) from pressure (Pa) and temperature (K)."""
    return pressure_pa * _AIR_MOLAR_MASS_KG_PER_MOL / (_GAS_CONSTANT_J_PER_MOL_K * temp_k)
