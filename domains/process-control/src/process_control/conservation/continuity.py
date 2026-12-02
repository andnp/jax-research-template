"""Petersen-matrix residuals follow Gujer & Larsen (1995), Water Sci. Technol. 31(2):1."""

from jax.typing import ArrayLike
from process_control.conservation.composition import totals


def continuity_residuals(stoichiometry: ArrayLike, composition: ArrayLike):
    """Return each process row's residual for every conserved composition total."""
    return totals(stoichiometry, composition)
