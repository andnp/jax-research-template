"""Empirical k·θ^(T−T_ref) rate correction, following Metcalf & Eddy (2003), Wastewater Engineering, 4th ed."""

import jax


def theta_correction(
    value: jax.Array | float,
    theta: jax.Array | float,
    temperature: jax.Array | float,
    reference_temperature: jax.Array | float,
):
    return value * theta ** (temperature - reference_temperature)
