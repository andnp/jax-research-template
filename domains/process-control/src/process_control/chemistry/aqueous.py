"""Default aqueous registry assembled from source-specific chemistry records."""

from process_control.chemistry.aqueous_species import AQUEOUS_SPECIES
from process_control.chemistry.constants.bates_pinching_1949 import AMMONIUM_KA, WATER_AUTOIONIZATION
from process_control.chemistry.constants.hershey_1988 import SULFIDE_KA1
from process_control.chemistry.constants.morris_1966 import HYPOCHLOROUS_KA
from process_control.chemistry.constants.phreeqc_wateq import BISULFATE_KA
from process_control.chemistry.constants.plummer_busenberg_1982 import CARBON_DIOXIDE_STAR, CARBONATE_KA1, CARBONATE_KA2
from process_control.chemistry.constants.sander_2011 import NO_HENRY
from process_control.chemistry.constants.sander_2023 import HENRY_RECORDS
from process_control.chemistry.species import AcidBaseFamily, Registry
from process_control.citations import Citation

_FAMILIES = (
    AcidBaseFamily("carbonate", ("CO2_star", "HCO3-", "CO3--"), (CARBONATE_KA1, CARBONATE_KA2), CARBONATE_KA1.sources),
    # pKa2 exceeds 17 (Ellis & Giggenbach 1971; Schoonen & Barnes 1988), so S-- is omitted.
    # The truncated ladder is limited to pH 12.
    AcidBaseFamily("sulfide", ("H2S", "HS-"), (SULFIDE_KA1,), SULFIDE_KA1.sources, 12.0),
    AcidBaseFamily("hypochlorous", ("HOCl", "OCl-"), (HYPOCHLOROUS_KA,), HYPOCHLOROUS_KA.sources),
    AcidBaseFamily("ammonium", ("NH4+", "NH3"), (AMMONIUM_KA,), AMMONIUM_KA.sources),
    AcidBaseFamily("bisulfate", ("HSO4-", "SO4--"), (BISULFATE_KA,), BISULFATE_KA.sources),
)

_HENRY = (*HENRY_RECORDS[:5], NO_HENRY, *HENRY_RECORDS[5:])
DEFAULT_REGISTRY = Registry(AQUEOUS_SPECIES, (CARBON_DIOXIDE_STAR,), _FAMILIES, _HENRY, WATER_AUTOIONIZATION)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('W. Giggenbach',),
        year=1971,
        title='Optical spectra of highly alkaline sulfide solutions and the second dissociation constant of hydrogen sulfide',
        venue='Inorganic Chemistry',
        doi='10.1021/ic50101a002',
        note='Measured pKa2 ≈17.1; supports omission of S2− from the pH≤12 registry ladder.',
    ),
    Citation(
        authors=('M. A. A. Schoonen', 'H. L. Barnes'),
        year=1988,
        title='The stability of sulfide minerals and the chemistry of sulfide solutions',
        venue='Economic Geology',
        note='Named corroborating sulfide-equilibrium source for the high second dissociation constant.',
    ),
)
