"""One-at-a-time sweep of calibrated coordinates to their search bounds."""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from process_control.citations import Citation
from process_control.sysid.parameter_space import ParameterSpace


def bound_sensitivity[T](
    space: ParameterSpace,
    params: T,
    values: jax.Array,
    metric: Callable[[T], jax.Array],
) -> jax.Array:
    """Evaluate the metric with each coordinate moved to its lower and upper bound in turn."""
    lower, upper = space.bounds
    results: list[jax.Array] = []
    for index in range(len(space.coordinates)):
        for bound in (lower, upper):
            moved = values.at[index].set(bound[index])
            results.append(metric(space.decode(params, moved)))
    stacked = jnp.stack(results)
    return stacked.reshape((len(space.coordinates), 2, *stacked.shape[1:]))


CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=(
            "Saltelli, A.",
            "Ratto, M.",
            "Andres, T.",
            "Campolongo, F.",
            "Cariboni, J.",
            "Gatelli, D.",
            "Saisana, M.",
            "Tarantola, S.",
        ),
        year=2008,
        title="Global Sensitivity Analysis: The Primer",
        venue="Wiley. ISBN 978-0-470-05997-5",
        note="One-at-a-time screening",
    ),
)
