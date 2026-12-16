"""Anthonisen et al. (1976), J. Water Pollut. Control Fed. 48(5):835, Eqs. A2 and A4; source uses 273 + T, so inputs are kelvin."""

import math

import jax
import jax.numpy as jnp
from process_control.chemistry.speciation import fractions
from process_control.citations import Citation

_LN10 = math.log(10.0)


def log10_ka_ammonium(temperature_k: jax.Array):
    """Anthonisen et al. 1976 eq. A2, expressed as log10 Ka for NH4+ dissociation."""
    return -6344.0 / (jnp.asarray(temperature_k) * _LN10)


def log10_ka_nitrous_acid(temperature_k: jax.Array):
    """Anthonisen et al. 1976 eq. A4, expressed as log10 Ka for HNO2 dissociation."""
    return -2300.0 / (jnp.asarray(temperature_k) * _LN10)


def free_ammonia(total_ammonium_n: jax.Array, ph: jax.Array, temperature_k: jax.Array):
    """Free ammonia in mg N/L from total ammonia nitrogen, pH and temperature in K."""
    log_ka = log10_ka_ammonium(temperature_k)[..., None]
    neutral_fraction = fractions(log_ka, ph)[..., 1]
    # Anthonisen's 17/14 molecular-mass factor is omitted; concentration stays on an N basis.
    return jnp.asarray(total_ammonium_n) * neutral_fraction


def free_nitrous_acid(total_nitrite_n: jax.Array, ph: jax.Array, temperature_k: jax.Array):
    """Free nitrous acid in mg N/L from total nitrite nitrogen, pH and temperature in K."""
    log_ka = log10_ka_nitrous_acid(temperature_k)[..., None]
    neutral_fraction = fractions(log_ka, ph)[..., 0]
    # Anthonisen's 46/14 molecular-mass factor is omitted; concentration stays on an N basis.
    return jnp.asarray(total_nitrite_n) * neutral_fraction

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("A. C. Anthonisen", "R. C. Loehr", "T. B. S. Prakasam", "E. G. Srinath"),
        year=1976,
        title="Inhibition of nitrification by ammonia and nitrous acid",
        venue="Journal of the Water Pollution Control Federation 48(5), 835–852",
        note="Eqs. A2 and A4",
    ),
)
