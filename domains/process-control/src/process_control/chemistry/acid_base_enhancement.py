"""Film-theory enhancement of gas absorption by instantaneous reversible acid-base reactions.

Primitives transcribe Biard & Couvert 2013, Chem. Eng. J. 222:444-453, https://doi.org/10.1016/j.cej.2013.02.071
(eqs 16, 19, 22). The H2S composition is Azizi et al. 2014, Environ. Technol.,
https://doi.org/10.1080/09593330.2014.931470 (eq 27, Table A.3). The additive rule is Chang & Rochelle 1982,
Ind. Eng. Chem. Fundam. 21:379-385, https://doi.org/10.1021/i100008a011 (eq 12).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control.chemistry.reactive_absorption import co2_diffusivity_m2_per_s
from process_control.citations import Citation
from process_control.fluids.ionic_diffusivity import (
    bicarbonate_diffusivity_m2_per_s,
    carbonate_diffusivity_m2_per_s,
    hydrogen_ion_diffusivity_m2_per_s,
    hydroxide_diffusivity_m2_per_s,
)
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s

type Scalar = jax.Array | float

_LITERS_PER_M3 = 1000.0
_KELVIN_OFFSET = 273.15


class H2SLiquor(NamedTuple):
    """Bulk liquor concentrations in mol/m3."""

    h2s: Scalar
    bisulfide: Scalar
    hydroxide: Scalar
    hydrogen_ion: Scalar
    carbonate: Scalar
    bicarbonate: Scalar
    dissolved_co2: Scalar


class H2SAcidBaseConstants(NamedTuple):
    """Log10 of equilibrium constants in mol/L."""

    h2s_log_ka: Scalar
    water_log_kw: Scalar
    carbonate_log_ka1: Scalar
    carbonate_log_ka2: Scalar


def _stable_root(b: Scalar, c: Scalar) -> Scalar:
    """Return b + sqrt(b^2 + 4c), clamping the radicand at zero where the liquor strips A."""
    radicand = b * b + 4.0 * c
    # The inner where keeps the square root's gradient finite where the radicand is clamped.
    return b + jnp.where(radicand > 0.0, jnp.sqrt(jnp.where(radicand > 0.0, radicand, 1.0)), 0.0)


def _reaction_increment(numerator: Scalar, root: Scalar) -> Scalar:
    """numerator / root, taken as zero where the root vanishes (no reagent, no products, no driving force)."""
    return jnp.where(root > 0.0, numerator / jnp.where(root > 0.0, root, 1.0), 0.0)


def recombination_enhancement(
    interface_a: Scalar,
    bulk_b: Scalar,
    equilibrium_constant: Scalar,
    diffusivity_a: Scalar,
    diffusivity_b: Scalar,
    diffusivity_c: Scalar,
) -> Scalar:
    """Enhancement for A + B <=> C with K = C/(A B), Biard eq 19."""
    return 1.0 + diffusivity_b * bulk_b / (
        diffusivity_a * diffusivity_b / (equilibrium_constant * diffusivity_c)
        + diffusivity_a * interface_a
    )


def dissociation_enhancement(
    interface_a: Scalar,
    bulk_a: Scalar,
    bulk_c: Scalar,
    bulk_d: Scalar,
    equilibrium_constant: Scalar,
    diffusivity_a: Scalar,
    diffusivity_c: Scalar,
    diffusivity_d: Scalar,
) -> Scalar:
    """Enhancement for A <=> C + D with K = C D / A, Biard eq 22."""
    ratio = diffusivity_d / diffusivity_c
    b = bulk_c + ratio * bulk_d
    c = ratio * equilibrium_constant * (interface_a - bulk_a)
    return 1.0 + _reaction_increment(2.0 * (diffusivity_d / diffusivity_a) * equilibrium_constant, _stable_root(b, c))


def proton_exchange_enhancement(
    interface_a: Scalar,
    bulk_a: Scalar,
    bulk_b: Scalar,
    bulk_c: Scalar,
    bulk_d: Scalar,
    equilibrium_constant: Scalar,
    diffusivity_a: Scalar,
    diffusivity_b: Scalar,
    diffusivity_c: Scalar,
    diffusivity_d: Scalar,
) -> Scalar:
    """Enhancement for A + B <=> C + D with K = C D/(A B), Biard eq 16."""
    ratio = diffusivity_d / diffusivity_c
    b = bulk_c + ratio * bulk_d + (diffusivity_d / diffusivity_b) * equilibrium_constant * interface_a
    c = ratio * equilibrium_constant * bulk_b * (interface_a - bulk_a)
    return 1.0 + _reaction_increment(
        2.0 * (diffusivity_d / diffusivity_a) * equilibrium_constant * bulk_b, _stable_root(b, c)
    )


def h2s_acid_base_enhancement(
    interface_h2s_mol_per_m3: Scalar,
    liquor: H2SLiquor,
    constants: H2SAcidBaseConstants,
    temperature_k: Scalar,
) -> Scalar:
    """Acid-base enhancement of H2S uptake, Azizi 2014 eq 27: E_HO + E_H2O + E_CO3 + E_HCO3 - 3."""
    d_h2s = h2s_liquid_diffusivity_m2_per_s(temperature_k - _KELVIN_OFFSET)
    # No HS- diffusivity is published; Biard & Couvert 2013 Table 3 use the molecular H2S value.
    d_hs = d_h2s
    d_oh = hydroxide_diffusivity_m2_per_s(temperature_k)
    d_h = hydrogen_ion_diffusivity_m2_per_s(temperature_k)
    d_co3 = carbonate_diffusivity_m2_per_s(temperature_k)
    d_hco3 = bicarbonate_diffusivity_m2_per_s(temperature_k)
    d_co2 = co2_diffusivity_m2_per_s(temperature_k)

    k_ho = 10.0 ** (constants.h2s_log_ka - constants.water_log_kw) / _LITERS_PER_M3
    k_h2o = 10.0**constants.h2s_log_ka * _LITERS_PER_M3
    k_co3 = 10.0 ** (constants.h2s_log_ka - constants.carbonate_log_ka2)
    k_hco3 = 10.0 ** (constants.h2s_log_ka - constants.carbonate_log_ka1)

    e_ho = recombination_enhancement(interface_h2s_mol_per_m3, liquor.hydroxide, k_ho, d_h2s, d_oh, d_hs)
    e_h2o = dissociation_enhancement(
        interface_h2s_mol_per_m3,
        liquor.h2s,
        liquor.bisulfide,
        liquor.hydrogen_ion,
        k_h2o,
        d_h2s,
        d_hs,
        d_h,
    )
    e_co3 = proton_exchange_enhancement(
        interface_h2s_mol_per_m3,
        liquor.h2s,
        liquor.carbonate,
        liquor.bisulfide,
        liquor.bicarbonate,
        k_co3,
        d_h2s,
        d_co3,
        d_hs,
        d_hco3,
    )
    e_hco3 = proton_exchange_enhancement(
        interface_h2s_mol_per_m3,
        liquor.h2s,
        liquor.bicarbonate,
        liquor.bisulfide,
        liquor.dissolved_co2,
        k_hco3,
        d_h2s,
        d_hco3,
        d_hs,
        d_co2,
    )
    return e_ho + e_h2o + e_co3 + e_hco3 - 3.0

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Biard', 'Couvert'),
        year=2013,
        title='Overview of mass transfer enhancement factor determination for acidic and basic compounds absorption in water',
        venue='Chemical Engineering Journal 222, 444–453',
        doi='10.1016/j.cej.2013.02.071',
    ),
    Citation(
        authors=('Azizi', 'Biard', 'Couvert', 'Ben Amor'),
        year=2014,
        title='Simulation of hydrogen sulphide absorption in alkaline solution using a packed column',
        venue='Environmental Technology',
        doi='10.1080/09593330.2014.931470',
        note='Eq. 27, Table A.3',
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
