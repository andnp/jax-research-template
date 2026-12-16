"""Ratkowsky square-root growth model, following Ratkowsky et al. (1983), J. Bacteriol. 154(3):1222, as used in Hiatt & Grady (2008b, Table 3)."""

import jax
import jax.numpy as jnp

from process_control.citations import Citation


def ratkowsky(
    temperature: jax.Array | float,
    minimum: jax.Array | float,
    maximum: jax.Array | float,
    b: jax.Array | float,
    c: jax.Array | float,
):
    rate = (b * (temperature - minimum) * (1.0 - jnp.exp(c * (temperature - maximum)))) ** 2
    return jnp.where((temperature > minimum) & (temperature < maximum), rate, 0.0)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Ratkowsky', 'Lowry', 'McMeekin', 'Stokes', 'Chandler'),
        year=1983,
        title='Model for bacterial culture growth rate throughout the entire biokinetic temperature range',
        venue='Journal of Bacteriology 154(3), 1222–1226',
    ),
)
