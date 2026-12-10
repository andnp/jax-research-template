"""Air-free water density at 1 atm, Kell (1975), J. Chem. Eng. Data 20(1):97.

Coefficients as reproduced in NIST J. Res. 97(3):335 (1992),
https://nvlpubs.nist.gov/nistpubs/jres/097/jresv97n3p335_a1b.pdf. Valid 0-150 °C on IPTS-68.
"""

import jax


def water_density(temp_c: jax.Array | float):
    """Water density (kg/m³) at 1 atm from temperature (°C)."""
    t = temp_c
    polynomial = (
        999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3 + 105.56302e-9 * t**4 - 280.54253e-12 * t**5
    )
    return polynomial / (1.0 + 16.879850e-3 * t)
