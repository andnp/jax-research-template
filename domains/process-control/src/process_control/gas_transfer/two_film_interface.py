"""Interfacial liquid concentration for two-film gas transfer with an enhanced liquid film.

Azizi et al. (2014), Environ. Technol., https://doi.org/10.1080/09593330.2014.931470, eq 26; the same closure
as Vilmain et al. (2014), eqs 5-8.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from process_control.citations import Citation
from process_control.root_finding import bisect_decreasing

_BISECTION_STEPS = 60


class FilmInterface(NamedTuple):
    concentration: jax.Array  # C*, mol/m³
    enhancement: jax.Array  # E(C*)


def interface_concentration(
    bulk_liquid_mol_per_m3: ArrayLike,
    bulk_gas_mol_per_m3: ArrayLike,
    gas_liquid_ratio: ArrayLike,
    gas_film_m_per_s: ArrayLike,
    liquid_film_m_per_s: ArrayLike,
    enhancement: Callable[[jax.Array], jax.Array],
) -> FilmInterface:
    """Interfacial liquid concentration where gas-film and enhanced liquid-film fluxes balance."""
    c_l, c_g, m, k_g, k_l = jnp.broadcast_arrays(
        *(
            jnp.asarray(value, dtype=float)
            for value in (
                bulk_liquid_mol_per_m3,
                bulk_gas_mol_per_m3,
                gas_liquid_ratio,
                gas_film_m_per_s,
                liquid_film_m_per_s,
            )
        )
    )

    def residual(c_star: jax.Array) -> jax.Array:
        return c_l + k_g * (c_g - m * c_l) / (m * k_g + enhancement(c_star) * k_l) - c_star

    # The residual is non-negative at the lower bracket and non-positive at the upper, for absorption and stripping alike.
    # The root is unique when stripping, and when absorbing if -(C* - C_L)·E'(C*) < E(C*) - 1, which film-theory
    # enhancement factors satisfy.
    c_star = bisect_decreasing(
        residual, jnp.minimum(c_l, c_g / m), jnp.maximum(c_l, c_g / m), _BISECTION_STEPS
    )
    return FilmInterface(c_star, enhancement(c_star))
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('M. Azizi', 'P.-F. Biard', 'A. Couvert', 'M. Ben Amor'),
        year=2014,
        title='Simulation of hydrogen sulphide absorption in alkaline solution using a packed column',
        venue='Environmental Technology',
        doi='10.1080/09593330.2014.931470',
        note='Enhanced-film interfacial closure, Eq. 26.',
    ),
    Citation(
        authors=('J.-B. Vilmain', 'V. Courousse', 'P.-F. Biard', 'M. Azizi', 'A. Couvert'),
        year=2014,
        title='Kinetic study of hydrogen sulfide absorption in aqueous chlorine solution',
        venue='Chemical Engineering Research and Design',
        doi='10.1016/j.cherd.2013.07.015',
        note='Equivalent closure, Eqs. 5–8.',
    ),
)
