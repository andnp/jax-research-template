"""Empirical k·θ^(T−T_ref) rate correction, following Metcalf & Eddy (2003), Wastewater Engineering, 4th ed."""

import jax

from process_control.citations import Citation


def theta_correction(
    value: jax.Array | float,
    theta: jax.Array | float,
    temperature: jax.Array | float,
    reference_temperature: jax.Array | float,
):
    return value * theta ** (temperature - reference_temperature)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Tchobanoglous', 'Burton', 'Stensel'),
        year=2003,
        title='Wastewater Engineering: Treatment and Reuse',
        venue='Metcalf & Eddy, 4th ed.',
    ),
)
