"""Fixed-step bisection for residuals that change sign inside a bracket."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def bisect_decreasing(
    residual: Callable[[jax.Array], jax.Array], lower: ArrayLike, upper: ArrayLike, steps: int
) -> jax.Array:
    """Root of a residual that is ≥ 0 at `lower` and ≤ 0 at `upper`, by `steps` fixed bisections; jit- and vmap-safe.

    The residual is only evaluated at midpoints, so it may be undefined at the bracket endpoints.
    """
    lo, hi = jnp.broadcast_arrays(jnp.asarray(lower, dtype=float), jnp.asarray(upper, dtype=float))

    def bisect_step(_: int, bounds: tuple[jax.Array, jax.Array]):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        above_root = residual(mid) > 0.0
        return jnp.where(above_root, mid, lo), jnp.where(above_root, hi, mid)

    lo, hi = jax.lax.fori_loop(0, steps, bisect_step, (lo, hi))
    return 0.5 * (lo + hi)
