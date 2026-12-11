"""Scrubber column assembly for the Trimeric H₂S process and two-film absorber law."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control.chemistry.acid_base_enhancement import H2SLiquor
from process_control.chemistry.aqueous import WATER_AUTOIONIZATION
from process_control.chemistry.speciation import hydroxide_mol_per_m3
from process_control.streams import Stream
from process_control.streams import mix as mix_streams
from process_control.units.h2s_scrubber.contactor import (
    ContactorLiquor,
    ContactorParams,
    ContactorResult,
    GasInlet,
    compute_removal,
)
from process_control.units.h2s_scrubber.film_enhancement import FilmLiquor
from process_control.units.h2s_scrubber.liquor import LIQUID_BASIS, LIQUID_SCHEMA
from process_control.units.h2s_scrubber.speciation import form, speciate
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation

_SULFIDE = LIQUID_SCHEMA.index("total_sulfide")
_FREE_CHLORINE = LIQUID_SCHEMA.index("free_chlorine")
# Contactors express oxidant on an mg-NaOCl/L basis.
_NAOCL_G_PER_MOL = 74.44


class ScrubberColumnResult(NamedTuple):
    stream: Stream
    liquor: jax.Array
    ph: jax.Array
    hydroxide: jax.Array
    oxidant: jax.Array
    alkalinity: jax.Array
    dissolved_co2: jax.Array
    removal: ContactorResult
    converged: jax.Array


def process_column(
    recirculation: Stream,
    caustic: Stream,
    bleach: Stream,
    gas: GasInlet,
    temperature_k: jax.Array,
    pressure_pa: jax.Array,
    sulfate_fraction: float,
    params: ContactorParams,
) -> ScrubberColumnResult:
    stream = mix_streams(recirculation, caustic, bleach, temperature_k=temperature_k, pressure_pa=pressure_pa)
    liquor = oxidation(sulfate_fraction).transform_amounts(stream.components)[0]
    speciation = speciate(liquor, temperature_k)
    ph = speciation.ph
    water_log_kw = WATER_AUTOIONIZATION.evaluate(temperature_k).value
    hydroxide = hydroxide_mol_per_m3(ph, water_log_kw)
    oxidant = liquor[_FREE_CHLORINE] * _NAOCL_G_PER_MOL
    alkalinity = LIQUID_BASIS.strong_charge(liquor)
    forms = speciation.forms_mol_per_m3
    film = FilmLiquor(
        acid_base=H2SLiquor(
            h2s=form(forms, "H2S"),
            bisulfide=form(forms, "HS-"),
            hydroxide=hydroxide,
            hydrogen_ion=10.0 ** (-ph) * 1000.0,
            carbonate=form(forms, "CO3--"),
            bicarbonate=form(forms, "HCO3-"),
            dissolved_co2=form(forms, "CO2_star"),
        ),
        hypochlorous_mol_per_m3=form(forms, "HOCl"),
        hypochlorite_mol_per_m3=form(forms, "OCl-"),
    )
    removal = compute_removal(
        gas,
        ContactorLiquor(ph=ph, film=film),
        recirc_flow=stream.flow,
        liquid_temperature_c=temperature_k - 273.15,
        params=params,
    )
    dissolved_co2 = form(forms, "CO2_star")
    return ScrubberColumnResult(stream, liquor, ph, hydroxide, oxidant, alkalinity, dissolved_co2, removal, speciation.converged)


def relaxation_average(relaxation: jax.Array) -> jax.Array:
    return jnp.where(relaxation > 1e-6, -jnp.expm1(-relaxation) / jnp.maximum(relaxation, 1e-6), 1.0)
