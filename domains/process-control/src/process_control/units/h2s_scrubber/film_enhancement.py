"""H2S liquid-film enhancement from acid-base and free-chlorine reactions.

Acid-base terms follow Azizi et al. 2014, Environ. Technol., https://doi.org/10.1080/09593330.2014.931470 (eq 27), and
the chlorine term follows Vilmain et al. 2014, Chem. Eng. Res. Des. 92(2):191-204, https://doi.org/10.1016/j.cherd.2013.07.015.
The sum-minus-one combination is Chang & Rochelle 1982, Ind. Eng. Chem. Fundam. 21:379-385,
https://doi.org/10.1021/i100008a011 (eq 12).
"""

from typing import NamedTuple

import jax

from process_control.chemistry.acid_base_enhancement import (
    H2SAcidBaseConstants,
    H2SLiquor,
    h2s_acid_base_enhancement,
)
from process_control.chemistry.aqueous import DEFAULT_REGISTRY, WATER_AUTOIONIZATION
from process_control.chemistry.chlorine_enhancement import chlorine_enhancement
from process_control.citations import Citation
from process_control.fluids.ionic_diffusivity import (
    hypochlorite_diffusivity_m2_per_s,
    hypochlorous_acid_diffusivity_m2_per_s,
)
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s

_Scalar = jax.Array | float
_KELVIN_OFFSET = 273.15

_H2S_LOG_KA = DEFAULT_REGISTRY.get_family("sulfide").log_ka[0]
_CARBONATE_LOG_KA1 = DEFAULT_REGISTRY.get_family("carbonate").log_ka[0]
_CARBONATE_LOG_KA2 = DEFAULT_REGISTRY.get_family("carbonate").log_ka[1]


class FilmLiquor(NamedTuple):
    acid_base: H2SLiquor
    hypochlorous_mol_per_m3: _Scalar
    hypochlorite_mol_per_m3: _Scalar


def h2s_film_enhancement(
    interface_h2s_mol_per_m3: _Scalar,
    liquor: FilmLiquor,
    liquid_film_m_per_s: _Scalar,
    temperature_k: jax.Array,
) -> jax.Array:
    """E = E_ab + E_Cl - 1: Azizi eq 27 acid-base terms plus Vilmain's chlorine term, combined by the sum-minus-one rule."""
    # Chang & Rochelle's rule is exact for noninteracting instantaneous reversible reactions; applying it across the
    # irreversible chlorine oxidation is our extension (docs/specs/2026-10-10-process-control-physics/10-h2s-column-transfer.md).
    constants = H2SAcidBaseConstants(
        h2s_log_ka=_H2S_LOG_KA.evaluate(temperature_k).value,
        water_log_kw=WATER_AUTOIONIZATION.evaluate(temperature_k).value,
        carbonate_log_ka1=_CARBONATE_LOG_KA1.evaluate(temperature_k).value,
        carbonate_log_ka2=_CARBONATE_LOG_KA2.evaluate(temperature_k).value,
    )
    e_ab = h2s_acid_base_enhancement(interface_h2s_mol_per_m3, liquor.acid_base, constants, temperature_k)
    e_cl = chlorine_enhancement(
        interface_h2s_mol_per_m3,
        liquor.hypochlorous_mol_per_m3,
        liquor.hypochlorite_mol_per_m3,
        liquid_film_m_per_s,
        h2s_liquid_diffusivity_m2_per_s(temperature_k - _KELVIN_OFFSET),
        hypochlorous_acid_diffusivity_m2_per_s(temperature_k),
        hypochlorite_diffusivity_m2_per_s(temperature_k),
    ).enhancement
    return e_ab + e_cl - 1.0

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Azizi', 'Biard', 'Couvert', 'Ben Amor'),
        year=2014,
        title='Simulation of hydrogen sulphide absorption in alkaline solution using a packed column',
        venue='Environmental Technology',
        doi='10.1080/09593330.2014.931470',
        note='Eq. 27, Table A.3',
    ),
    Citation(
        authors=('Vilmain', 'Courousse'),
        year=2014,
        title='Kinetic study of hydrogen sulfide absorption in aqueous chlorine solution',
        venue='Chemical Engineering Research and Design 92(2), 191–204',
        doi='10.1016/j.cherd.2013.07.015',
    ),
    Citation(
        authors=('Chang', 'Rochelle'),
        year=1982,
        title='Mass transfer enhanced by equilibrium reactions',
        venue='Industrial & Engineering Chemistry Fundamentals 21, 379–385',
        doi='10.1021/i100008a011',
        note='Eq. 12',
    ),
)
