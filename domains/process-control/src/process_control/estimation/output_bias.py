"""Per-sensor output bias: the mean recent gap between observed and predicted sensors."""

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("C. R. Cutler", "B. L. Ramaker"),
        year=1980,
        title="Dynamic matrix control — a computer control algorithm",
        venue="Joint Automatic Control Conference",
    ),
    Citation(
        authors=("K. R. Muske", "T. A. Badgwell"),
        year=2002,
        title="Disturbance modeling for offset-free linear model predictive control",
        venue="Journal of Process Control 12(5), 617–632",
    ),
)


@jax_dataclass
class OutputBias:
    """Per-sensor bias and the number of valid rows averaged into it."""

    bias: jax.Array
    count: jax.Array


def output_bias(
    observed: jax.Array,
    predicted: jax.Array,
    valid: jax.Array,
    window: int,
) -> OutputBias:
    """Mean of observed minus predicted over each sensor's last `window` valid rows.

    Sensors with no valid rows in the window get bias 0 and count 0.
    """
    if observed.ndim != 2:
        raise ValueError(f"observed must have shape (rows, sensors), got {observed.shape}; reshape it to two dimensions")
    if predicted.shape != observed.shape:
        raise ValueError(f"predicted must match observed shape {observed.shape}, got {predicted.shape}")
    if valid.shape != observed.shape:
        raise ValueError(f"valid must match observed shape {observed.shape}, got {valid.shape}; broadcast row validity first")
    if not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be an integer of at least 1 row, got {window!r}")

    valid = valid.astype(bool)
    from_end = jnp.cumsum(valid[::-1], axis=0)[::-1]
    in_window = valid & (from_end <= window)
    count = jnp.sum(in_window, axis=0, dtype=jnp.int32)
    total = jnp.sum(jnp.where(in_window, observed - predicted, 0.0), axis=0)
    bias = total / jnp.maximum(count, 1)
    return OutputBias(bias=bias, count=count)
