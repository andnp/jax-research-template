"""Batched bounded parameter search for bound process models.

Sobol direction numbers use the Joe–Kuo (2008) tables; sequence construction
follows Bratley and Fox (1988).
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from process_control.citations import Citation
from process_control.model import Params
from process_control.sysid.parameter_space import ParameterSpace

_SOBOL_BITS = 32
_SOBOL_POLYNOMIALS = (
    1, 3, 7, 11, 13, 19, 25, 37, 41, 47, 55, 59, 61, 67, 91, 97,
)
_SOBOL_INITIAL_DIRECTIONS = (
    (),
    (1,),
    (1, 3),
    (1, 3, 1),
    (1, 1, 1),
    (1, 1, 3, 3),
    (1, 3, 5, 13),
    (1, 1, 5, 5, 17),
    (1, 1, 5, 5, 5),
    (1, 1, 7, 11, 19),
    (1, 1, 5, 1, 1),
    (1, 1, 1, 3, 11),
    (1, 3, 5, 5, 31),
    (1, 3, 3, 9, 7, 49),
    (1, 1, 1, 15, 21, 21),
    (1, 3, 1, 13, 27, 49),
)


def _sobol_direction_numbers(dimension: int) -> np.ndarray:
    if not 1 <= dimension <= len(_SOBOL_POLYNOMIALS):
        raise ValueError(f"Sobol dimension must be within [1, {len(_SOBOL_POLYNOMIALS)}]")
    directions = np.zeros((dimension, _SOBOL_BITS), dtype=np.uint32)
    for dim in range(dimension):
        initial = _SOBOL_INITIAL_DIRECTIONS[dim]
        degree = len(initial)
        for index, value in enumerate(initial):
            directions[dim, index] = np.uint32(value << (_SOBOL_BITS - index - 1))
        if degree == 0:
            directions[dim] = np.asarray(
                [1 << (_SOBOL_BITS - index - 1) for index in range(_SOBOL_BITS)],
                dtype=np.uint32,
            )
            continue
        coefficient = (_SOBOL_POLYNOMIALS[dim] >> 1) & ((1 << (degree - 1)) - 1)
        for index in range(degree, _SOBOL_BITS):
            value = directions[dim, index - degree] ^ (directions[dim, index - degree] >> np.uint32(degree))
            for offset in range(1, degree):
                if (coefficient >> (degree - 1 - offset)) & 1:
                    value ^= directions[dim, index - offset]
            directions[dim, index] = value
    return directions


def _sobol_unit_points(dimension: int, count: int, seed: int, scramble: bool) -> np.ndarray:
    directions = _sobol_direction_numbers(dimension)
    points = np.zeros((count, dimension), dtype=np.uint32)
    for index in range(1, count):
        bit = (index & -index).bit_length() - 1
        points[index] = points[index - 1] ^ directions[:, bit]
    if scramble:
        shift = np.random.default_rng(seed).integers(0, 2**_SOBOL_BITS, dimension, dtype=np.uint32)
        points ^= shift
    return points.astype(np.float64) / 2**_SOBOL_BITS


@dataclass(frozen=True, slots=True)
class SearchState:
    """Random key and sampling distribution for resumable search."""

    key: jax.Array
    mean: jax.Array
    scale: jax.Array


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Scored candidate vectors and their objective history."""

    candidates: jax.Array
    scores: jax.Array
    best_vector: jax.Array
    best_score: jax.Array
    history: tuple[float, ...]
    state: SearchState | None = None


def sobol_candidates(space: ParameterSpace, count: int, seed: int = 0) -> jax.Array:
    """Generate digitally shifted Sobol points mapped to declared bounds."""
    if count < 1:
        raise ValueError("candidate count must be positive")
    lower, upper = space.bounds
    unit = _sobol_unit_points(len(space.coordinates), count, seed, scramble=True)
    return lower + jnp.asarray(unit) * (upper - lower)


def score_candidates(
    space: ParameterSpace,
    base: Params,
    candidates: jax.Array,
    objective: Callable[[Params], jax.Array],
) -> jax.Array:
    """Evaluate one scalar objective for each candidate Params pytree."""
    if candidates.ndim != 2 or candidates.shape[1] != len(space.coordinates):
        raise ValueError("candidates must have shape (count, coordinate_count)")

    def evaluate(vector: jax.Array) -> jax.Array:
        return objective(space.decode(base, vector))

    return jax.vmap(evaluate)(candidates)


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("S. Joe", "F. Y. Kuo"),
        year=2008,
        title="Constructing Sobol sequences with better two-dimensional projections",
        venue="SIAM Journal on Scientific Computing 30(5), 2635–2654",
        doi="10.1137/070709359",
    ),
    Citation(
        authors=("P. Bratley", "B. L. Fox"),
        year=1988,
        title="Algorithm 659: Implementing Sobol's quasirandom sequence generator",
        venue="ACM Transactions on Mathematical Software 14(1), 88–100",
        doi="10.1145/42288.214372",
    ),
)
