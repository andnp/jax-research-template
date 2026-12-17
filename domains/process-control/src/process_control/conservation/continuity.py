"""Petersen-matrix residuals follow Gujer & Larsen (1995), Water Sci. Technol. 31(2):1."""

import jax.numpy as jnp
from jax.typing import ArrayLike
from process_control.conservation.composition import totals


def continuity_residuals(stoichiometry: ArrayLike, composition: ArrayLike):
    """Return each process row's residual for every conserved composition total."""
    return totals(stoichiometry, composition)


def inventory_residual(before: ArrayLike, after: ArrayLike, **transfers: ArrayLike):
    """Return after minus before minus signed transfers, with positive in and negative out."""
    before_array = jnp.asarray(before)
    after_array = jnp.asarray(after)
    if before_array.shape != after_array.shape:
        raise ValueError(f"after shape {after_array.shape} does not match before shape {before_array.shape}")
    residual = after_array - before_array
    for name, transfer in transfers.items():
        transfer_array = jnp.asarray(transfer)
        if transfer_array.shape != after_array.shape:
            raise ValueError(f"transfer {name!r} shape {transfer_array.shape} does not match after shape {after_array.shape}")
        residual = residual - transfer_array
    return residual
