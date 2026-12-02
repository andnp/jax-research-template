"""Scrubber liquor basis, stock preparation, acid-base speciation and ORP measurement."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.basis import FamilyTotal, Retained, make_aqueous_basis
from process_control.chemistry.network import row_component_basis
from process_control.chemistry.redox import HYPOCHLOROUS_CHLORIDE, SULFATE_SULFIDE, ElectrodeCalibration, electrode_potential_mv
from process_control.chemistry.speciation import DEFAULT_CONTROLS, SolveControls, evaluate_constants, solve_ideal_charge_balance
from process_control.chemistry.stocks import StockChannels, caustic_from_mass_fraction, hypochlorite_from_assay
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
STOCK_CHANNELS = StockChannels(
    sodium="sodium", chloride="chloride", chlorate="chlorate", free_chlorine="free_chlorine", carbonate="total_carbonate"
)

_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")
_THIOSULFATE_ROW = LIQUID_SCHEMA.index("thiosulfate")
_SULFATE_ROW = LIQUID_SCHEMA.index("total_sulfate")
# Keeps the Nernst logarithm finite where a couple's species is exactly absent.
_REDOX_FLOOR_MOL_PER_M3 = 1e-9
_STANDARD_PRESSURE_PA = 101325.0


def caustic_stock(mass_fraction: ArrayLike, density_kg_per_l: ArrayLike, temperature_k: ArrayLike):
    """Sodium hydroxide dosing stock."""
    return caustic_from_mass_fraction(
        channels=STOCK_CHANNELS,
        mass_fraction=mass_fraction,
        density_kg_per_l=density_kg_per_l,
        temperature_k=temperature_k,
        pressure_pa=_STANDARD_PRESSURE_PA,
        source="configured caustic strength",
        date="nominal",
    )


def hypochlorite_stock(
    available_cl2_g_per_l: ArrayLike, density_kg_per_l: ArrayLike, temperature_k: ArrayLike, excess_naoh_g_per_l: ArrayLike = 0.0
):
    """Sodium hypochlorite dosing stock from its available-chlorine assay."""
    return hypochlorite_from_assay(
        channels=STOCK_CHANNELS,
        available_cl2_g_per_l=available_cl2_g_per_l,
        density_kg_per_l=density_kg_per_l,
        temperature_k=temperature_k,
        pressure_pa=_STANDARD_PRESSURE_PA,
        source="configured hypochlorite assay",
        date="nominal",
        excess_naoh_g_per_l=excess_naoh_g_per_l,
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


def liquor_readings(concentrations: jax.Array, temperature_c: jax.Array, calibration: ElectrodeCalibration):
    temperature_k = temperature_c + 273.15
    result = speciate(concentrations, temperature_k)
    return result.ph, orp_mv(concentrations, result.ph, result.forms_mol_per_m3, temperature_k, calibration)


def form(speciation_forms: jax.Array, name: str):
    """One speciated form's concentration (mol/m3) by species name."""
    return speciation_forms[..., LIQUID_BASIS.speciation.form_names.index(name)]


def orp_mv(concentrations: jax.Array, ph: jax.Array, speciation_forms: jax.Array, temperature_k: ArrayLike, calibration: ElectrodeCalibration):
    """Electrode ORP: HOCl/Cl- while chlorine is in excess, else the SO4--/HS- couple."""
    index = LIQUID_SCHEMA.index
    floor = _REDOX_FLOOR_MOL_PER_M3
    chlorine = electrode_potential_mv(
        HYPOCHLOROUS_CHLORIDE,
        jnp.maximum(form(speciation_forms, "HOCl"), floor),
        jnp.maximum(concentrations[..., index("chloride")], floor),
        ph,
        temperature_k,
        calibration,
    )
    sulfur = electrode_potential_mv(
        SULFATE_SULFIDE,
        jnp.maximum(form(speciation_forms, "SO4--"), floor),
        jnp.maximum(form(speciation_forms, "HS-"), floor),
        ph,
        temperature_k,
        calibration,
    )
    oxidising = concentrations[..., index("free_chlorine")] > concentrations[..., index("total_sulfide")]
    return jnp.where(oxidising, chlorine, sulfur)
