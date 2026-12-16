"""Default aqueous species records use IUPAC standard atomic weights: https://iupac.qmul.ac.uk/AtWt/."""

from process_control.chemistry.constants.iupac_atomic_weights import MOLAR_MASSES_G_PER_MOL
from process_control.chemistry.species import Species
from process_control.citations import Citation

_IUPAC_ATOMIC_WEIGHTS = Citation(
    authors=("T. Prohaska", "J. Irrgeher", "J. Benefield", "et al."),
    year=2022,
    title="Standard atomic weights of the elements 2021 (IUPAC Technical Report)",
    venue="Pure and Applied Chemistry 94(5), 573–600",
    doi="10.1515/pac-2019-0603",
)

AQUEOUS_SPECIES = (
    Species("H+", 1, MOLAR_MASSES_G_PER_MOL["H+"], (("H", 1),), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("OH-", -1, MOLAR_MASSES_G_PER_MOL["OH-"], (("O", 1), ("H", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("Na+", 1, MOLAR_MASSES_G_PER_MOL["Na+"], (("Na", 1),), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("Cl-", -1, MOLAR_MASSES_G_PER_MOL["Cl-"], (("Cl", 1),), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("HCO3-", -1, MOLAR_MASSES_G_PER_MOL["HCO3-"], (("H", 1), ("C", 1), ("O", 3)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("CO3--", -2, MOLAR_MASSES_G_PER_MOL["CO3--"], (("C", 1), ("O", 3)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("H2S", 0, MOLAR_MASSES_G_PER_MOL["H2S"], (("H", 2), ("S", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("HS-", -1, MOLAR_MASSES_G_PER_MOL["HS-"], (("H", 1), ("S", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("HOCl", 0, MOLAR_MASSES_G_PER_MOL["HOCl"], (("H", 1), ("O", 1), ("Cl", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("OCl-", -1, MOLAR_MASSES_G_PER_MOL["OCl-"], (("O", 1), ("Cl", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("NH4+", 1, MOLAR_MASSES_G_PER_MOL["NH4+"], (("N", 1), ("H", 4)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("NH3", 0, MOLAR_MASSES_G_PER_MOL["NH3"], (("N", 1), ("H", 3)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("HSO4-", -1, MOLAR_MASSES_G_PER_MOL["HSO4-"], (("H", 1), ("S", 1), ("O", 4)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("SO4--", -2, MOLAR_MASSES_G_PER_MOL["SO4--"], (("S", 1), ("O", 4)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("CO2", 0, MOLAR_MASSES_G_PER_MOL["CO2"], (("C", 1), ("O", 2)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("O2", 0, MOLAR_MASSES_G_PER_MOL["O2"], (("O", 2),), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("N2O", 0, MOLAR_MASSES_G_PER_MOL["N2O"], (("N", 2), ("O", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("N2", 0, MOLAR_MASSES_G_PER_MOL["N2"], (("N", 2),), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("NO", 0, MOLAR_MASSES_G_PER_MOL["NO"], (("N", 1), ("O", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("CH4", 0, MOLAR_MASSES_G_PER_MOL["CH4"], (("C", 1), ("H", 4)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("H2O", 0, MOLAR_MASSES_G_PER_MOL["H2O"], (("H", 2), ("O", 1)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("ClO3-", -1, MOLAR_MASSES_G_PER_MOL["ClO3-"], (("Cl", 1), ("O", 3)), (_IUPAC_ATOMIC_WEIGHTS,)),
    Species("S2O3--", -2, MOLAR_MASSES_G_PER_MOL["S2O3--"], (("S", 2), ("O", 3)), (_IUPAC_ATOMIC_WEIGHTS,)),
    # Transported solid sulfur counts mol S, so one mol S8 is represented as eight mol S.
    Species("S8(s)", 0, MOLAR_MASSES_G_PER_MOL["S8(s)"], (("S", 8),), (_IUPAC_ATOMIC_WEIGHTS,)),
)

CITATIONS: tuple[Citation, ...] = (
    _IUPAC_ATOMIC_WEIGHTS,
)
