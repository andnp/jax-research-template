"""BSM1 oxygen saturation following Lide (2004), scaled by Vanrolleghem et al. (2009), Eqs. 12–13."""

import jax
import jax.numpy as jnp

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
