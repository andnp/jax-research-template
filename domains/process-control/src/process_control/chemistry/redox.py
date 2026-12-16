import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K
from process_control.citations import Citation

# CODATA 2018 Faraday constant, C/mol: https://pml.nist.gov/cuu/pdf/JPCRD2018CODATA.pdf
FARADAY_C_PER_MOL = 96485.33212

_LN10 = math.log(10.0)


@dataclass(frozen=True)
class RedoxCouple:
    """A half reaction Ox + m H+ + n e- <=> Red (+ water) with one oxidized and one reduced solute, versus SHE."""

    name: str
    standard_potential_v: float
    electrons: int
    protons: int
    sources: tuple[Citation, ...]

    def __post_init__(self):
        if self.electrons <= 0:
            raise ValueError(f"{self.name}: electrons must be positive")
        if not self.sources:
            raise ValueError(f"{self.name}: at least one source is required")


@jax_dataclass
class ElectrodeCalibration:
    """Electrode reading of the HOCl/Cl- couple in mV, a Nernst-feature observation surrogate (spec 03, section 5).

    The reading is offset_mv + 1000 E0 + slope_factor x the Nernst term, less an optional labelled
    reduced-sulfur term. Field probes read a non-Nernstian mixed potential (Victorin, Hellström &
    Rylander 1972, doi:10.1017/S0022172400022361), so every coefficient here is fitted, not derived.
    """

    offset_mv: float | jax.Array = 0.0
    slope_factor: float | jax.Array = 1.0
    # Candidate empirical surrogate from spec 03, not a sourced poisoning law. Fitted in the plant refit; 0 disables it.
    reduced_sulfur_mv_per_decade: float | jax.Array = 0.0
    reduced_sulfur_scale_mol_per_m3: float | jax.Array = 1.0
    # Numerical low-signal policy, not a physical detection limit: the couple has no finite reading at zero
    # HOCl. Calibrate on exhausted-liquor readings.
    low_signal_hocl_mol_per_m3: float | jax.Array = 1e-9


# Bard, Parsons & Jordan 1985, Standard Potentials in Aqueous Solution, as tabulated at
# https://en.wikipedia.org/wiki/Table_of_standard_electrode_potentials
HYPOCHLOROUS_CHLORIDE = RedoxCouple(
    "HOCl + H+ + 2e- <=> Cl- + H2O",
    1.482,
    2,
    1,
    (
        Citation(
            authors=("A. J. Bard", "R. Parsons", "J. Jordan"),
            year=1985,
            title="Standard Potentials in Aqueous Solution",
            venue="Marcel Dekker",
        ),
    ),
)

def nernst_potential_v(
    couple: RedoxCouple,
    oxidized_mol_per_m3: ArrayLike,
    reduced_mol_per_m3: ArrayLike,
    ph: ArrayLike,
    temperature_k: ArrayLike,
):
    """Ideal Nernst potential versus SHE; concentrations stand in for activities, so only their ratio matters."""
    slope = GAS_CONSTANT_J_PER_MOL_K * jnp.asarray(temperature_k) * _LN10 / (couple.electrons * FARADAY_C_PER_MOL)
    log_ratio = jnp.log10(jnp.asarray(oxidized_mol_per_m3) / jnp.asarray(reduced_mol_per_m3))
    return couple.standard_potential_v + slope * (log_ratio - couple.protons * jnp.asarray(ph))


def electrode_potential_mv(
    couple: RedoxCouple,
    oxidized_mol_per_m3: ArrayLike,
    reduced_mol_per_m3: ArrayLike,
    ph: ArrayLike,
    temperature_k: ArrayLike,
    calibration: ElectrodeCalibration,
):
    """What a calibrated electrode reads for this couple, in mV."""
    ideal = nernst_potential_v(couple, oxidized_mol_per_m3, reduced_mol_per_m3, ph, temperature_k)
    nernst_term = ideal - couple.standard_potential_v
    return calibration.offset_mv + 1000.0 * (couple.standard_potential_v + calibration.slope_factor * nernst_term)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('CODATA',),
        year=2018,
        title='CODATA recommended values of the fundamental physical constants',
        venue='NIST',
        url='https://pml.nist.gov/cuu/pdf/JPCRD2018CODATA.pdf',
        note='Faraday constant.',
    ),
    Citation(
        authors=('A. J. Bard', 'R. Parsons', 'J. Jordan'),
        year=1985,
        title='Standard Potentials in Aqueous Solution',
        venue='Marcel Dekker',
        note='Standard potential for the HOCl/Cl− couple.',
    ),
    Citation(
        authors=('K. Victorin', 'T. Hellström', 'R. Rylander'),
        year=1972,
        title='Redox potential measurements for determining the disinfecting power of chlorinated water',
        venue='Journal of Hygiene',
        doi='10.1017/S0022172400022361',
        note='Motivation for treating field ORP as calibrated mixed potential; surrogate coefficients are plant-fit.',
    ),
)
