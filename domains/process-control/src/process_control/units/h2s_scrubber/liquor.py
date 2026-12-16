"""Scrubber liquor component basis and schema."""

from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.basis import FamilyTotal, Retained, make_aqueous_basis
from process_control.chemistry.network import row_component_basis
from process_control.components import ComponentSchema

LIQUID_BASIS = make_aqueous_basis(
    DEFAULT_REGISTRY,
    (
        Retained("sodium", "Na+"),
        Retained("chloride", "Cl-"),
        Retained("chlorate", "ClO3-"),
        FamilyTotal("free_chlorine", "hypochlorous", "Cl"),
        FamilyTotal("total_carbonate", "carbonate", "C", extra_members=("CO2",)),
        FamilyTotal("total_sulfide", "sulfide", "S"),
        FamilyTotal("total_sulfate", "bisulfate", "S"),
        Retained("elemental_sulfur", "S8(s)", per_mol=8.0),
        Retained("thiosulfate", "S2O3--"),
    ),
    eliminated=("H+", "OH-", "H2O"),
)
LIQUID_SCHEMA = ComponentSchema(
    names=LIQUID_BASIS.names,
    particulate=(False,) * len(LIQUID_BASIS.rows),
    tss_factor=(0.0,) * len(LIQUID_BASIS.rows),
    bases=tuple(row_component_basis(LIQUID_BASIS, row) for row in LIQUID_BASIS.rows),
)

CITATION_EXCEPTION: str = 'Declares scrubber liquor component names, units and carrier basis only; species constants and reaction stoichiometry are defined in chemistry records.'
