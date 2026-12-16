"""Liquid-film enhancement of H2S absorption by free chlorine, after Vilmain et al. (2014).

H2S reacts irreversibly and in parallel with ClO⁻ and HOCl in the film. The film solution is the
approximate form of Onda et al. (1970), Chem. Eng. Sci. 25:1023-1031, as given by Vilmain et al. (2014),
Chem. Eng. Res. Des. 92(2):191-204, https://doi.org/10.1016/j.cherd.2013.07.015, eqs 42-45.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control.chemistry.reactive_absorption import enhancement_factor
from process_control.citations import Citation
from process_control.root_finding import bisect_decreasing

# Vilmain reports these at 293 K only; they are held constant over temperature.
H2S_HYPOCHLORITE_RATE_M3_PER_MOL_S = 6.75e3
H2S_HYPOCHLOROUS_RATE_M3_PER_MOL_S = 1.62e2

_BISECTION_STEPS = 60
# Keeps the concentration ratios finite when no H2S reaches the interface; with no chlorine the terms vanish.
_MIN_INTERFACE_H2S_MOL_PER_M3 = 1e-12


class ChlorineEnhancement(NamedTuple):
    enhancement: jax.Array
    hypochlorous_interface_ratio: jax.Array
    hypochlorite_interface_ratio: jax.Array


def _hypochlorite_depletion(hypochlorous_depletion: jax.Array, r: jax.Array) -> jax.Array:
    """Eq 45 as 1 − y from 1 − x, rearranged so it never subtracts from 1."""
    x = 1.0 - hypochlorous_depletion
    depletion = r * hypochlorous_depletion
    # Vilmain's y goes negative once ClO⁻ is exhausted at the interface; it is bounded at zero here.
    return jnp.clip(depletion * (5.0 + x) / (6.0 * x + 5.0 * depletion), 0.0, 1.0)


def chlorine_enhancement(
    interface_h2s_mol_per_m3: ArrayLike,
    hypochlorous_mol_per_m3: ArrayLike,
    hypochlorite_mol_per_m3: ArrayLike,
    liquid_film_m_per_s: ArrayLike,
    h2s_diffusivity_m2_per_s: ArrayLike,
    hypochlorous_diffusivity_m2_per_s: ArrayLike,
    hypochlorite_diffusivity_m2_per_s: ArrayLike,
):
    """Enhancement factor for H2S absorbed into liquor with free chlorine, with the interface HOCl and ClO⁻ ratios."""
    c_star, c_hocl, c_ocl, k_l, d_h2s, d_hocl, d_ocl = jnp.broadcast_arrays(
        *(
            jnp.asarray(value, dtype=float)
            for value in (
                interface_h2s_mol_per_m3,
                hypochlorous_mol_per_m3,
                hypochlorite_mol_per_m3,
                liquid_film_m_per_s,
                h2s_diffusivity_m2_per_s,
                hypochlorous_diffusivity_m2_per_s,
                hypochlorite_diffusivity_m2_per_s,
            )
        )
    )
    c_star = jnp.maximum(c_star, _MIN_INTERFACE_H2S_MOL_PER_M3)
    r = (d_hocl / d_ocl) * (H2S_HYPOCHLORITE_RATE_M3_PER_MOL_S / H2S_HYPOCHLOROUS_RATE_M3_PER_MOL_S)

    # Solve on the depletions 1 − x and 1 − y: near x = 1 they are tiny, and float32 cannot carry them as x and y.
    def film_terms(hocl_depletion: jax.Array):
        ocl_depletion = _hypochlorite_depletion(hocl_depletion, r)
        reaction = (
            H2S_HYPOCHLOROUS_RATE_M3_PER_MOL_S * c_hocl * (1.0 - hocl_depletion)
            + H2S_HYPOCHLORITE_RATE_M3_PER_MOL_S * c_ocl * (1.0 - ocl_depletion)
        )
        film = enhancement_factor(jnp.sqrt(d_h2s * reaction / k_l**2))
        reagent_excess = (d_hocl / d_h2s) * (c_hocl / c_star) * hocl_depletion + (d_ocl / d_h2s) * (
            c_ocl / c_star
        ) * ocl_depletion
        return film, reagent_excess, ocl_depletion

    def residual(hocl_depletion: jax.Array) -> jax.Array:
        film, reagent_excess, _ = film_terms(hocl_depletion)
        return (film - 1.0) - reagent_excess

    hocl_depletion = bisect_decreasing(residual, jnp.zeros_like(c_star), jnp.ones_like(c_star), _BISECTION_STEPS)
    enhancement, _, ocl_depletion = film_terms(hocl_depletion)
    return ChlorineEnhancement(enhancement, 1.0 - hocl_depletion, 1.0 - ocl_depletion)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Vilmain', 'Courousse'),
        year=2014,
        title='Kinetic study of hydrogen sulfide absorption in aqueous chlorine solution',
        venue='Chemical Engineering Research and Design 92(2), 191–204',
        doi='10.1016/j.cherd.2013.07.015',
        note='Eqs. 42–45',
    ),
)
