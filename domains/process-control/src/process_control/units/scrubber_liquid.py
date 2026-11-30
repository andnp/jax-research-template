"""Scrubber recirculation liquor: its transported basis, dosing stocks, fast sulfide oxidation, pH and ORP.

Hypochlorite oxidises dissolved sulfide to sulfate or elemental sulfur far faster than the liquor turns over at scrubber
pH, so the oxidation is a fixed-yield fast closure: free chlorine and sulfide never coexist in the
stored state (Choppin & Faulkenberry 1937, https://doi.org/10.1021/ja01290a033).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.aqueous import DEFAULT_REGISTRY, WATER_AUTOIONIZATION
from process_control.chemistry.basis import FamilyTotal, Retained, make_aqueous_basis
from process_control.chemistry.fast_closure import make_fixed_yield_closure
from process_control.chemistry.network import row_component_basis
from process_control.chemistry.reactions import Reaction, compile_reactions
from process_control.chemistry.redox import HYPOCHLOROUS_CHLORIDE, SULFATE_SULFIDE, ElectrodeCalibration, electrode_potential_mv
from process_control.chemistry.speciation import DEFAULT_CONTROLS, STANDARD_CONCENTRATION_MOL_PER_M3, SolveControls, evaluate_constants, solve_ideal_charge_balance
from process_control.chemistry.stocks import StockChannels, caustic_from_mass_fraction, hypochlorite_from_assay
from process_control.components import ComponentSchema
from process_control.rate_laws.monod import monod
from process_control.temperature.arrhenius import arrhenius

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

SULFIDE_TO_SULFATE = Reaction(
    "sulfide_to_sulfate",
    (("HS-", -1), ("OCl-", -4), ("SO4--", 1), ("Cl-", 4), ("H+", 1)),
    "per mol S(-II) oxidised",
    sources=("Choppin & Faulkenberry 1937, https://doi.org/10.1021/ja01290a033",),
)
SULFIDE_TO_SULFUR = Reaction(
    "sulfide_to_sulfur",
    (("HS-", -1), ("OCl-", -1), ("S8(s)", Fraction(1, 8)), ("Cl-", 1), ("OH-", 1)),
    "per mol S(-II) oxidised",
    sources=("Choppin & Faulkenberry 1937, https://doi.org/10.1021/ja01290a033",),
)
_OXIDATION_REACTIONS = compile_reactions(DEFAULT_REGISTRY, (SULFIDE_TO_SULFATE, SULFIDE_TO_SULFUR))


@cache
def oxidation(sulfate_fraction: float):
    """Fast sulfide oxidation sending `sulfate_fraction` of the sulfide to sulfate and the rest to elemental sulfur."""
    return make_fixed_yield_closure(
        LIQUID_BASIS,
        _OXIDATION_REACTIONS,
        {SULFIDE_TO_SULFATE.name: sulfate_fraction, SULFIDE_TO_SULFUR.name: 1.0 - sulfate_fraction},
        "total_sulfide",
        "free_chlorine",
        ("chloride",),
        LIQUID_SCHEMA,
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


def form(speciation_forms: jax.Array, name: str):
    """One speciated form's concentration (mol/m3) by species name."""
    return speciation_forms[..., LIQUID_BASIS.speciation.form_names.index(name)]


def orp_mv(concentrations: jax.Array, ph: jax.Array, speciation_forms: jax.Array, temperature_k: ArrayLike, calibration: ElectrodeCalibration):
    """Electrode ORP: the HOCl/Cl- couple on the HOCl share while free chlorine is in excess, else the SO4--/HS- couple.

    Above the pKa the reading loses the couple's proton and the HOCl share's tenfold fall per pH: a plant's ORP reading
    falls 55-70 mV per unit of its own pH change before its bleach moves (015 diary). Retained thiosulfate is not a
    Nernstian couple on Pt, so it is not read and cannot switch the couple: only free sulfide can.
    """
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


def hydroxide_mol_per_m3(ph: jax.Array, temperature_k: ArrayLike):
    """Ideal [OH-] at a pH, from the water autoionization constant."""
    log_kw = WATER_AUTOIONIZATION.evaluate(jnp.asarray(temperature_k)).value
    return STANDARD_CONCENTRATION_MOL_PER_M3 * 10.0 ** (log_kw + ph)


HYPOCHLORITE_DECAY_RATE = "hypochlorite_decay_per_h"
HYPOCHLORITE_DECAY_ACTIVATION = "hypochlorite_decay_activation_k"
FREE_CHLORINE_DEMAND = "free_chlorine_demand_mol_per_m3_h"
FREE_CHLORINE_DEMAND_HALF_SATURATION = "free_chlorine_demand_half_saturation_mol_per_m3"
_DECAY_REFERENCE_K = 293.15


@jax_dataclass
class HypochloriteDecayParams:
    """First-order free-chlorine decay rate at 20 C and its Arrhenius activation temperature (Ea/R)."""

    rate_per_h: float | jax.Array = 0.0
    activation_temperature_k: float | jax.Array = 0.0

    def signals(self):
        return {HYPOCHLORITE_DECAY_RATE: jnp.asarray(self.rate_per_h), HYPOCHLORITE_DECAY_ACTIVATION: jnp.asarray(self.activation_temperature_k)}


@dataclass(frozen=True)
class HypochloriteDecay:
    """Self-decomposition of free chlorine to chloride and oxygen, 2 OCl- -> 2 Cl- + O2.

    In dilute liquor this metal-catalysed path is first order in hypochlorite and outruns the second-order
    chlorate path (Gordon, Adam & Bubnis 1995, AWWA Research Foundation, "Minimizing chlorate ion formation");
    the oxygen leaves with the gas.
    """

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (HYPOCHLORITE_DECAY_RATE, HYPOCHLORITE_DECAY_ACTIVATION)

    def add_to(self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array):
        rate = arrhenius(
            signals[HYPOCHLORITE_DECAY_RATE],
            signals[HYPOCHLORITE_DECAY_ACTIVATION],
            temperature_k,
            _DECAY_REFERENCE_K,
        ) * jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        return total.at[..., _FREE_CHLORINE_ROW].add(-rate).at[..., _CHLORIDE_ROW].add(rate)


@jax_dataclass
class FreeChlorineDemandParams:
    """Maximum free-chlorine demand per m3 of liquor and the free chlorine at which it runs at half that rate.

    A half-saturation constant much below 0.1 mol/m3 makes the exhausted liquor too stiff for the sump's substeps.
    """

    rate_mol_per_m3_h: float | jax.Array = 0.0
    half_saturation_mol_per_m3: float | jax.Array = 0.1

    def signals(self):
        return {FREE_CHLORINE_DEMAND: jnp.asarray(self.rate_mol_per_m3_h), FREE_CHLORINE_DEMAND_HALF_SATURATION: jnp.asarray(self.half_saturation_mol_per_m3)}


@dataclass(frozen=True)
class FreeChlorineDemand:
    """Free-chlorine consumption by co-absorbed reductants other than sulfide, saturating in free chlorine (Monod form).

    The reductants are consumed as fast as chlorine reaches them, so the rate D C/(K + C) is the prescribed maximum D in
    an oxidising liquor (C >> K) and falls in proportion to free chlorine as the liquor's reserve runs out, so it never
    drives the inventory negative. The reductant's products are not tracked; its chlorine leaves as chloride.
    """

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (FREE_CHLORINE_DEMAND, FREE_CHLORINE_DEMAND_HALF_SATURATION)

    def add_to(self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array):
        free_chlorine = jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        rate = signals[FREE_CHLORINE_DEMAND] * monod(free_chlorine, signals[FREE_CHLORINE_DEMAND_HALF_SATURATION])
        return total.at[..., _FREE_CHLORINE_ROW].add(-rate).at[..., _CHLORIDE_ROW].add(rate)


THIOSULFATE_OXIDATION_RATE = "thiosulfate_oxidation_m3_per_mol_h"
# S2O3-- + 4 OCl- + 2 OH- -> 2 SO4-- + 4 Cl- + H2O
_CHLORINE_PER_THIOSULFATE = 4.0
_SULFATE_PER_THIOSULFATE = 2.0


@jax_dataclass
class ThiosulfateOxidationParams:
    """Second-order rate of retained thiosulfate's oxidation to sulfate by free chlorine."""

    rate_m3_per_mol_h: float | jax.Array = 0.0

    def signals(self):
        return {THIOSULFATE_OXIDATION_RATE: jnp.asarray(self.rate_m3_per_mol_h)}


@dataclass(frozen=True)
class ThiosulfateOxidation:
    """Retained reduced sulfur, booked as thiosulfate, oxidised to sulfate by free chlorine at k [S2O3] [Cl2].

    Hypochlorite oxidises thiosulfate over minutes to tens of minutes at mM levels and pH 9-10 (US 4,908,215).
    """

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (THIOSULFATE_OXIDATION_RATE,)

    def add_to(self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array):
        del temperature_k
        free_chlorine = jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        rate = signals[THIOSULFATE_OXIDATION_RATE] * jnp.maximum(state[..., _THIOSULFATE_ROW], 0.0) * free_chlorine
        chlorine = _CHLORINE_PER_THIOSULFATE * rate
        return (
            total.at[..., _THIOSULFATE_ROW].add(-rate)
            .at[..., _SULFATE_ROW].add(_SULFATE_PER_THIOSULFATE * rate)
            .at[..., _FREE_CHLORINE_ROW].add(-chlorine)
            .at[..., _CHLORIDE_ROW].add(chlorine)
        )
