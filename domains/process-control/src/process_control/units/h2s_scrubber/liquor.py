"""Scrubber liquor basis, stock preparation, acid-base speciation and ORP measurement."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.basis import FamilyTotal, Retained, make_aqueous_basis
from process_control.chemistry.network import row_component_basis
from process_control.chemistry.speciation import DEFAULT_CONTROLS, SolveControls, evaluate_constants, solve_ideal_charge_balance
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


def speciate(concentrations: jax.Array, temperature_k: ArrayLike, controls: SolveControls = DEFAULT_CONTROLS):
    """Ideal charge-balance speciation of liquor concentrations over `LIQUID_SCHEMA`."""
    constants = evaluate_constants(LIQUID_BASIS.speciation, jnp.asarray(temperature_k))
    return solve_ideal_charge_balance(
        LIQUID_BASIS.speciation,
        LIQUID_BASIS.family_totals(concentrations),
        LIQUID_BASIS.strong_charge(concentrations),
        constants,
        controls,
    )


def form(speciation_forms: jax.Array, name: str):
    """One speciated form's concentration (mol/m3) by species name."""
    return speciation_forms[..., LIQUID_BASIS.speciation.form_names.index(name)]


