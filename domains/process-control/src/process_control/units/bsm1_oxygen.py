"""BSM1 oxygen saturation following Lide (2004) and Vanrolleghem et al. (2009)."""

import jax
import jax.numpy as jnp

from process_control.citations import Citation

# A chosen benchmark context, not a calibrated plant pressure: BSM1 models no hydraulics.
BSM1_PRESSURE_PA = 101325.0


def bsm1_oxygen_saturation(temperature: jax.Array):
    """O₂ saturation (g/m³) at a temperature (°C) by the BSM1_LT/BSM2 convention.

    Lide (2004) solubility correlation scaled so it reproduces S_O,sat = 8 g/m³ at 15°C,
    the BSM1 reference value. Vanrolleghem, Batstone & Pons (2009), "Temperature effects
    in BSM1_LT and BSM2", Eqs. 12–13: https://wwtmodels.pubpub.org/pub/01quq2jb
    """
    t_k_star = (temperature + 273.15) / 100.0
    lide_a, lide_b, lide_c = -66.7354, 87.4755, 24.4526
    solubility = 56.12 * jnp.exp(lide_a + lide_b / t_k_star + lide_c * jnp.log(t_k_star))
    return 0.09521660204 * 8.0 * 6791.5 * solubility
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Lide',),
        year=2004,
        title='CRC Handbook of Chemistry and Physics',
        venue='CRC Press',
        note='Oxygen solubility correlation coefficients.',
    ),
    Citation(
        authors=('P. A. Vanrolleghem', 'D. Batstone', 'M.-N. Pons'),
        year=2009,
        title='Temperature effects in BSM1_LT and BSM2',
        venue='Technical report',
        url='https://wwtmodels.pubpub.org/pub/01quq2jb',
        note='Eqs. 12–13 for temperature effects; selected pressure is benchmark context.',
    ),
    Citation(
        authors=('Alex et al.',),
        year=2008,
        title='Benchmark Simulation Model No. 1 (BSM1)',
        venue='Lund University report LTH-IEA-7229',
        url='https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf',
        note='BSM1 model configuration uses oxygen saturation of 8 g/m³; basis for the 15 °C reference value.',
    ),
)
