"""Air-free water density at 1 atm, Kell (1975), J. Chem. Eng. Data 20(1):97.

Coefficients as reproduced in NIST J. Res. 97(3):335 (1992),
https://nvlpubs.nist.gov/nistpubs/jres/097/jresv97n3p335_a1b.pdf. Valid 0-150 °C on IPTS-68.
"""

import jax
from process_control.citations import Citation


def water_density(temp_c: jax.Array | float):
    """Water density (kg/m³) at 1 atm from temperature (°C)."""
    t = temp_c
    polynomial = (
        999.83952 + 16.945176 * t - 7.9870401e-3 * t**2 - 46.170461e-6 * t**3 + 105.56302e-9 * t**4 - 280.54253e-12 * t**5
    )
    return polynomial / (1.0 + 16.879850e-3 * t)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Jones', 'Harris'),
        year=1992,
        title='ITS-90 Density of Water Formulation for Volumetric Standards Calibration',
        venue='Journal of Research of the National Institute of Standards and Technology',
        doi='10.6028/jres.097.013',
        url='https://nvlpubs.nist.gov/nistpubs/jres/097/jresv97n3p335_a1b.pdf',
        note='Eq. (3) reproduces the air-free water density coefficients attributed to Kell; this module evaluates that polynomial.',
    ),
)
