"""Petersen-matrix continuity projects composition totals as in Henze et al. (1987) and Gujer & Larsen (1995)."""

import jax.numpy as jnp
from jax.typing import ArrayLike


def totals(amounts: ArrayLike, composition: ArrayLike):
    """Project component amounts onto one or more aggregate composition totals."""
    return jnp.matmul(amounts, composition)
