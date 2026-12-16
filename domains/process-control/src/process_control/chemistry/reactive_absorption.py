"""Pseudo-first-order enhancement of liquid-film absorption by a fast reaction with a dissolved reagent.

Valid when the reagent is not depleted at the interface (Ha well below the instantaneous-reaction
limit), the usual regime for CO2 into dilute caustic.
"""

import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control.citations import Citation

_LITERS_PER_M3 = 1000.0
_SMALL_HATTA = 1e-4


def co2_hydroxide_rate_constant_m3_per_mol_s(temperature_k: ArrayLike):
    """Second-order rate constant of CO2 + OH- -> HCO3- at infinite dilution.

    Pohorecki & Moniuk 1988, https://doi.org/10.1016/0009-2509(88)85159-5:
    log10 k = 11.895 - 2382/T with k in L/(mol s).
    """
    return 10.0 ** (11.895 - 2382.0 / jnp.asarray(temperature_k)) / _LITERS_PER_M3


def co2_diffusivity_m2_per_s(temperature_k: ArrayLike):
    """Diffusivity of CO2 in water, D = 2.35e-6 exp(-2119/T) m2/s.

    Versteeg & van Swaaij 1988, https://doi.org/10.1021/je00051a011.
    """
    return 2.35e-6 * jnp.exp(-2119.0 / jnp.asarray(temperature_k))


def hatta_number(
    rate_constant_m3_per_mol_s: ArrayLike,
    reagent_mol_per_m3: ArrayLike,
    diffusivity_m2_per_s: ArrayLike,
    liquid_film_coefficient_m_per_s: ArrayLike,
):
    """Ha = sqrt(k2 [B] D) / kL."""
    first_order = jnp.asarray(rate_constant_m3_per_mol_s) * jnp.maximum(jnp.asarray(reagent_mol_per_m3), 0.0)
    return jnp.sqrt(first_order * jnp.asarray(diffusivity_m2_per_s)) / jnp.asarray(liquid_film_coefficient_m_per_s)


def enhancement_factor(hatta: ArrayLike):
    """Film-theory pseudo-first-order enhancement E = Ha / tanh(Ha), which tends to 1 as Ha -> 0."""
    ha = jnp.asarray(hatta)
    safe = jnp.where(ha < _SMALL_HATTA, 1.0, ha)
    return jnp.where(ha < _SMALL_HATTA, 1.0 + ha**2 / 3.0, safe / jnp.tanh(safe))

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Pohorecki', 'Moniuk'),
        year=1988,
        title='Kinetics of the reaction between carbon dioxide and hydroxyl ions in aqueous electrolyte solutions',
        venue='Chemical Engineering Science',
        doi='10.1016/0009-2509(88)85159-5',
    ),
    Citation(
        authors=('Versteeg', 'van Swaaij'),
        year=1988,
        title='Solubility and diffusivity of acid gases (CO2, N2O) in aqueous alkanolamine solutions',
        venue='Journal of Chemical and Engineering Data',
        doi='10.1021/je00051a011',
    ),
)
