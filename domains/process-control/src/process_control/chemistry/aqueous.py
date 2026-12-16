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

CITATION_EXCEPTION: str = "No verified published source covers every equation and parameter in this module."
