"""Packed-column gas-liquid contactor for H₂S scrubbing.

Maps inlet gas conditions and liquid-phase chemistry to:
  - H₂S removal efficiency (negative when the liquid strips H₂S back)
  - outlet H₂S concentration
  - sulfide load transferred to the scrubbing liquid

The contactor is stateless — it's a transfer function, not a dynamic
system.  All dynamics live in the sump chemistry model.

The column is a dilute counter-current absorber fed with the well-mixed
sump's liquor, whose back-pressure y* = m·x_in is linear in dissolved
sulfide at the liquid's pH. The Kremser solution lets an oxidant-free
liquid's composition change down the column, so one pass can strip no more
sulfide than the liquid carries in:

  outlet = y_in - φ(NTU, S) · (y_in - y*),  S = m·G/L

The transfer units come from the two-resistance height of a transfer unit,
HTU_OG = u_V/(β_V a) + m·u_V/(E·β_L a), with the packed-column film
coefficients of Billet & Schultes (1999) and the H₂S liquid-film enhancement
E at the bulk liquor and at the interface, where C* is solved from the
two-film balance. NTU = η·Z/HTU_OG, where η is a per-plant transfer multiplier.

References:
  - Packed-column film coefficients: Billet & Schultes (1999), Trans IChemE 77(A):498-504, doi:10.1205/026387699526520.
  - Liquid-film enhancement of H₂S by acid-base and hypochlorite reactions: Azizi et al.
    (2014), https://doi.org/10.1080/09593330.2014.931470, eqs 26-27; Vilmain et al. (2014),
    https://doi.org/10.1016/j.cherd.2013.07.015; sum-minus-one rule from Chang & Rochelle (1982).
  - Gas diffusivity: Fuller, Schettler & Giddings (1966). Liquid diffusivity: Tamimi et al. (1994).
  - NaOH/H₂S scrubbing reactions and the pH-dependent NaHS/Na₂S product
    split: Trimeric, "Caustic Scrubber Designs for H₂S Removal from
    Refinery Gas Streams" (AFPM AM-14-48, 2014),
    https://trimeric.com/assets/caustic-scrubber-designs-for-h2s-removal-from-refinery-gas-streams---afpm-2014.pdf
  - H₂S Henry's law constant and its temperature dependence: NIST
    WebBook, https://webbook.nist.gov/cgi/cbook.cgi?ID=C7783064
  - Two-film theory of gas absorption (Lewis & Whitman, 1924).
  - Transfer-unit form of dilute absorber design (NTU_OG): Seader, Henley
    & Roper, "Separation Process Principles".
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.aqueous import DEFAULT_REGISTRY
from process_control.chemistry.reactive_absorption import (
    co2_diffusivity_m2_per_s,
    co2_hydroxide_rate_constant_m3_per_mol_s,
    enhancement_factor,
    hatta_number,
)
from process_control.chemistry.solubility import equilibrium_partial_pressure, henry_hcp
from process_control.chemistry.speciation import fractions
from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K, STANDARD_PRESSURE_PA
from process_control.citations import Citation
from process_control.fluids.gas_diffusivity_fuller import (
    AIR_DIFFUSION_VOLUME,
    CO2_DIFFUSION_VOLUME,
    H2S_DIFFUSION_VOLUME,
    fuller_diffusivity_m2_per_s,
)
from process_control.fluids.liquid_diffusivity_tamimi import h2s_liquid_diffusivity_m2_per_s
from process_control.gas_transfer.billet_schultes_1999 import PLASTIC_PALL_50, Packing
from process_control.gas_transfer.kremser import kremser_fraction
from process_control.gas_transfer.packed_column import ColumnFilms, column_films
from process_control.gas_transfer.two_film_interface import interface_concentration
from process_control.units.h2s_scrubber.film_enhancement import FilmLiquor, h2s_film_enhancement

_H2S_KA1 = DEFAULT_REGISTRY.get_family("sulfide").log_ka[0]
_H2S_MOLAR_MASS = DEFAULT_REGISTRY.get_species("H2S").molar_mass_g_per_mol
_CO2_MOLAR_MASS = DEFAULT_REGISTRY.get_species("CO2").molar_mass_g_per_mol
_H2S_HENRY = DEFAULT_REGISTRY.get_henry("H2S")
_CO2_HENRY = DEFAULT_REGISTRY.get_henry("CO2")
# Dry air, g/mol (CIPM-2007, as in fluids/air_density.py).
_AIR_MOLAR_MASS = 28.96546
_KELVIN_OFFSET = 273.15


@jax_dataclass
class ContactorParams:
    """Packed scrubber column; defaults are Azizi et al. (2014) Table 2's central case."""

    # Azizi eq 14 (Roustan flooding) at Table 2's central case (packing factor 82 1/m, L/G = 3 by mass, 293 K) gives
    # U_flood ≈ 3.2 m/s; 10 000 m3/h at U_G = 0.70 U_flood needs 1.24 m2.
    column_area_m2: float | jax.Array = 1.24
    packed_height_m: float | jax.Array = 3.0
    packing: Packing = PLASTIC_PALL_50
    # Plant transfer multiplier η on NTU: maldistribution and the lumped-stage approximation, fitted per plant.
    transfer_multiplier: float | jax.Array = 1.0
    pressure_pa: float | jax.Array = STANDARD_PRESSURE_PA  # Pa – column pressure


@dataclass(frozen=True)
class GasInlet:
    """Incoming gas stream conditions."""

    gas_flow: jax.Array  # m³/h
    h2s_ppm: jax.Array  # ppmv H₂S in inlet gas
    temperature: jax.Array  # °C


class ContactorLiquor(NamedTuple):
    """Sump liquor at the column feed: pH and speciated concentrations for the film model."""

    ph: jax.Array
    film: FilmLiquor  # mol/m³


@dataclass(frozen=True)
class ContactorResult:
    """Contactor outputs for one timestep."""

    removal_efficiency: jax.Array  # negative when the liquid strips H₂S into the gas
    outlet_h2s_ppm: jax.Array  # ppmv
    sulfide_load: jax.Array  # mg/min transferred to liquid (negative: leaving it)
    equilibration_flow: jax.Array  # m³/h of liquid the column brings to equilibrium with the gas, at most the recirculation


def compute_removal(
    gas_inlet: GasInlet,
    liquor: ContactorLiquor,
    recirc_flow: jax.Array,
    liquid_temperature_c: jax.Array,
    params: ContactorParams,
) -> ContactorResult:
    """Compute H₂S removal for current conditions from the inlet gas, the feed liquor, recirculation (m³/h) and liquid temperature (°C)."""
    liquid_temperature_k = liquid_temperature_c + _KELVIN_OFFSET
    gas_temperature_k = gas_inlet.temperature + _KELVIN_OFFSET
    y_in = gas_inlet.h2s_ppm
    film = liquor.film
    sulfide = (film.acid_base.h2s + film.acid_base.bisulfide) * _H2S_MOLAR_MASS

    # mg/h of H₂S per (ppmv × m³/h) by the ideal gas law at the inlet temperature (0 °C molar volume 22.414 L/mol).
    density_mg_per_h = _H2S_MOLAR_MASS / 22.414 * 273.15 / gas_temperature_k
    # Equilibrium is at the liquid temperature; it is linear in dissolved sulfide at the liquid's pH.
    slope = h2s_equilibrium_ppmv(jnp.ones_like(liquor.ph), liquor.ph, liquid_temperature_c, params.pressure_pa)
    # Free oxidant consumes absorbed sulfide in the liquid film, so only an oxidant-free liquid builds back-pressure down the column.
    oxidant = film.hypochlorous_mol_per_m3 + film.hypochlorite_mol_per_m3
    # A stopped fan or recirculation pump leaves no counter-current flow, outside the film correlations: no transfer.
    # The placeholder flows only keep the unused branch finite.
    flowing = (gas_inlet.gas_flow > 0.0) & (recirc_flow > 0.0)
    liquid_flow = jnp.where(flowing, recirc_flow, 1.0)
    capacity_ratio = slope * gas_inlet.gas_flow * density_mg_per_h / (1000.0 * liquid_flow)
    stripping_factor = jnp.where(oxidant > 0.0, 0.0, capacity_ratio)

    film_gas = replace(gas_inlet, gas_flow=jnp.where(flowing, gas_inlet.gas_flow, 1.0))
    ntu = jnp.where(
        flowing, _transfer_units(film_gas, liquor, liquid_flow, liquid_temperature_k, y_in, params), 0.0
    )
    fraction = kremser_fraction(ntu, stripping_factor)
    outlet_h2s = y_in - fraction * (y_in - slope * sulfide)
    efficiency = jnp.where(y_in > 0, 1.0 - outlet_h2s / y_in, 0.0)
    sulfide_load = (y_in - outlet_h2s) * gas_inlet.gas_flow * density_mg_per_h / 60.0

    return ContactorResult(
        removal_efficiency=efficiency,
        outlet_h2s_ppm=outlet_h2s,
        sulfide_load=sulfide_load,
        equilibration_flow=fraction * stripping_factor * recirc_flow,
    )


def _transfer_units(
    gas_inlet: GasInlet,
    liquor: ContactorLiquor,
    recirc_flow: jax.Array,
    liquid_temperature_k: jax.Array,
    y_in: jax.Array,
    params: ContactorParams,
) -> jax.Array:
    liquid_temperature_c = liquid_temperature_k - _KELVIN_OFFSET
    films = _solute_films(
        gas_inlet.gas_flow,
        recirc_flow,
        liquid_temperature_c,
        gas_inlet.temperature,
        params,
        h2s_liquid_diffusivity_m2_per_s(liquid_temperature_c),
        _H2S_MOLAR_MASS,
        H2S_DIFFUSION_VOLUME,
    )
    # Dimensionless gas/liquid ratio of molecular H₂S at equilibrium: C_G = m·C_L.
    m = 1.0 / (henry_hcp(_H2S_HENRY, liquid_temperature_k).value * GAS_CONSTANT_J_PER_MOL_K * liquid_temperature_k)
    # The inlet gas sets the largest C*, hence the smallest E down the column: a conservative lumping.
    # At the liquid temperature, the same as m, so C_G = m·C_L exactly when y_in is the liquor's back-pressure.
    c_gas = y_in * 1e-6 * params.pressure_pa / (GAS_CONSTANT_J_PER_MOL_K * liquid_temperature_k)
    interface = interface_concentration(
        liquor.film.acid_base.h2s,
        c_gas,
        m,
        films.gas_film_m_per_s,
        films.liquid_film_m_per_s,
        lambda c_star: h2s_film_enhancement(c_star, liquor.film, films.liquid_film_m_per_s, liquid_temperature_k),
    )
    return _ntu_from_films(films, m, interface.enhancement, params)


def _solute_films(
    gas_flow_m3_per_h: jax.Array,
    recirc_flow_m3_per_h: jax.Array,
    liquid_temperature_c: jax.Array,
    gas_temperature_c: jax.Array,
    params: ContactorParams,
    liquid_diffusivity_m2_per_s: jax.Array,
    molar_mass_g_per_mol: float,
    diffusion_volume: float,
) -> ColumnFilms:
    gas_temperature_k = gas_temperature_c + _KELVIN_OFFSET
    return column_films(
        gas_flow_m3_per_h,
        recirc_flow_m3_per_h,
        params.column_area_m2,
        params.packing,
        liquid_temperature_c,
        gas_temperature_c,
        params.pressure_pa,
        liquid_diffusivity_m2_per_s,
        fuller_diffusivity_m2_per_s(
            gas_temperature_k,
            params.pressure_pa / STANDARD_PRESSURE_PA,
            molar_mass_g_per_mol,
            _AIR_MOLAR_MASS,
            diffusion_volume,
            AIR_DIFFUSION_VOLUME,
        ),
    )


def _ntu_from_films(films: ColumnFilms, m: jax.Array, enhancement: jax.Array, params: ContactorParams) -> jax.Array:
    """NTU = η·Z/HTU_OG with the two-resistance HTU_OG = u_V/(β_V a) + m·u_V/(E·β_L a)."""
    htu = films.gas_velocity_m_per_s / films.gas_side_beta_a_per_s + m * films.gas_velocity_m_per_s / (
        enhancement * films.liquid_side_beta_a_per_s
    )
    return params.transfer_multiplier * params.packed_height_m / htu


def h2s_equilibrium_ppmv(
    sulfide: jax.Array,
    ph: jax.Array,
    temperature_c: jax.Array,
    pressure_pa: float | jax.Array,
) -> jax.Array:
    """Gas-phase H₂S (ppmv) in equilibrium with dissolved total sulfide (mg/L) at the liquid's pH and temperature."""
    temperature_k = temperature_c + 273.15
    log_ka1 = _H2S_KA1.evaluate(temperature_k).value
    unionized_fraction = fractions(log_ka1[..., None], ph)[..., 0]
    # mg/L equals g/m³, so this is mol/m³; sulfide is on an mg-H₂S basis like the sump's sulfide state.
    molecular_h2s = sulfide / _H2S_MOLAR_MASS * unionized_fraction
    hcp = henry_hcp(_H2S_HENRY, temperature_k).value
    partial_pressure = equilibrium_partial_pressure(hcp, molecular_h2s)
    return partial_pressure / pressure_pa * 1e6


def co2_absorption_mol_per_h(
    gas_flow_m3_per_h: jax.Array,
    recirc_flow_m3_per_h: jax.Array,
    co2_ppm: jax.Array,
    hydroxide_mol_per_m3: jax.Array,
    dissolved_co2_mol_per_m3: jax.Array,
    liquid_temperature_c: jax.Array,
    gas_temperature_c: jax.Array,
    params: ContactorParams,
) -> jax.Array:
    """CO2 absorbed (mol/h) across the column's two-film transfer, enhanced by reaction with OH-.

    The well-mixed liquid's CO2(aq) sets a back-pressure y* by Henry's law at the liquid temperature,
    and the gas closes 1 - exp(-NTU) of its gap to y*; a liquid above y_in strips CO2. The HTU is the
    H2S two-resistance form on the same column films, with CO2's diffusivities and the enhancement
    E from the OH- Hatta number at the column's liquid-film coefficient. The gas flow is converted to
    moles at the gas temperature.
    """
    liquid_temperature_k = liquid_temperature_c + _KELVIN_OFFSET
    gas_temperature_k = gas_temperature_c + _KELVIN_OFFSET
    liquid_diffusivity = co2_diffusivity_m2_per_s(liquid_temperature_k)
    flowing = (gas_flow_m3_per_h > 0.0) & (recirc_flow_m3_per_h > 0.0)
    films = _solute_films(
        jnp.where(flowing, gas_flow_m3_per_h, 1.0),
        jnp.where(flowing, recirc_flow_m3_per_h, 1.0),
        liquid_temperature_c,
        gas_temperature_c,
        params,
        liquid_diffusivity,
        _CO2_MOLAR_MASS,
        CO2_DIFFUSION_VOLUME,
    )
    hatta = hatta_number(
        co2_hydroxide_rate_constant_m3_per_mol_s(liquid_temperature_k),
        hydroxide_mol_per_m3,
        liquid_diffusivity,
        films.liquid_film_m_per_s,
    )
    hcp = henry_hcp(_CO2_HENRY, liquid_temperature_k).value
    m = 1.0 / (hcp * GAS_CONSTANT_J_PER_MOL_K * liquid_temperature_k)
    ntu = jnp.where(flowing, _ntu_from_films(films, m, enhancement_factor(hatta), params), 0.0)
    back_pressure_ppm = equilibrium_partial_pressure(hcp, dissolved_co2_mol_per_m3) / params.pressure_pa * 1e6
    gas_mol_per_h = gas_flow_m3_per_h * params.pressure_pa / (GAS_CONSTANT_J_PER_MOL_K * gas_temperature_k)
    return gas_mol_per_h * (co2_ppm - back_pressure_ppm) * 1e-6 * -jnp.expm1(-ntu)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Billet', 'Schultes'),
        year=1999,
        title='Prediction of mass transfer columns with dumped and arranged packings: Updated summary of the calculation method of Billet and Schultes',
        venue='Chemical Engineering Research and Design 77(6), 498–504',
        doi='10.1205/026387699526520',
    ),
)
