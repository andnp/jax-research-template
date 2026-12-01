"""Reduced-order gas-liquid contactor for H₂S scrubbing.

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

NTU follows the two-resistance form 1/K_OG = 1/k_G + H/(k_L·E):
  - gas flow — k_G·a ∝ G^0.7, so NTU ∝ G^-0.3 (less contact time)
  - liquid flow — wetted area grows with liquid load
  - oxidant (bleach) and alkalinity (caustic) — reaction enhancement E of
    the liquid film, which shrinks the liquid-side resistance
  - back-pressure y* — set by the sump's pH, dissolved sulfide and the
    gas temperature, so caustic and bleach act through sump chemistry

References:
  - NaOH/H₂S scrubbing reactions and the pH-dependent NaHS/Na₂S product
    split: Trimeric, "Caustic Scrubber Designs for H₂S Removal from
    Refinery Gas Streams" (AFPM AM-14-48, 2014),
    https://trimeric.com/assets/caustic-scrubber-designs-for-h2s-removal-from-refinery-gas-streams---afpm-2014.pdf
  - H₂S Henry's law constant and its temperature dependence: NIST
    WebBook, https://webbook.nist.gov/cgi/cbook.cgi?ID=C7783064
  - pH/alkalinity/temperature/L-G dependence of packed-column H₂S
    absorption: Azizi et al., https://pubmed.ncbi.nlm.nih.gov/25244138/
  - Two-film theory of gas absorption (Lewis & Whitman, 1924): additive
    gas- and liquid-film resistances with a chemical-enhancement factor.
  - Transfer-unit form of dilute absorber design (NTU_OG): Seader, Henley
    & Roper, "Separation Process Principles".
"""

from dataclasses import dataclass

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
from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K

_H2S_KA1 = DEFAULT_REGISTRY.get_family("sulfide").log_ka[0]
_H2S_MOLAR_MASS = DEFAULT_REGISTRY.get_species("H2S").molar_mass_g_per_mol
_H2S_HENRY = DEFAULT_REGISTRY.get_henry("H2S")
_CO2_HENRY = DEFAULT_REGISTRY.get_henry("CO2")


@jax_dataclass
class ContactorParams:
    """Gas-liquid contactor parameters."""

    ntu_ref: float | jax.Array = 3.0  # transfer units at nominal flows, without reaction limits
    nominal_gas_flow: float | jax.Array = 500.0  # m³/h – design gas flow
    gas_flow_exponent: float | jax.Array = -0.3  # NTU ∝ (G/G_nom)^exp (k_G·a ∝ G^0.7)
    nominal_recirc: float | jax.Array = 50.0  # m³/h – design recirculation rate
    liquid_flow_exponent: float | jax.Array = 0.3  # NTU ∝ (L/L_nom)^exp (wetted area grows with liquid load)
    liquid_resistance: float | jax.Array = 0.5  # liquid-to-gas film resistance ratio without reaction
    oxidant_enhancement_conc: float | jax.Array = 3.0  # mg/L – oxidant doubling the liquid-film rate
    alkalinity_enhancement_conc: float | jax.Array = 2.0  # meq/L – alkalinity doubling the liquid-film rate
    pressure_pa: float | jax.Array = 101325.0  # Pa – column pressure
    # CO2 uptake is liquid-film controlled. First-principles placeholders, to be fitted: kL ~ 1e-4 m/s
    # is typical of random packing, and kL a V ~ 720 m3/h takes a ~ 100 m2/m3 over ~20 m3 of packing.
    co2_liquid_film_m_per_s: float | jax.Array = 1e-4
    co2_transfer_m3_per_h: float | jax.Array = 720.0


@dataclass(frozen=True)
class GasInlet:
    """Incoming gas stream conditions."""

    gas_flow: jax.Array  # m³/h
    h2s_ppm: jax.Array  # ppmv H₂S in inlet gas
    temperature: jax.Array  # °C


@dataclass(frozen=True)
class ContactorResult:
    """Contactor outputs for one timestep."""

    removal_efficiency: jax.Array  # negative when the liquid strips H₂S into the gas
    outlet_h2s_ppm: jax.Array  # ppmv
    sulfide_load: jax.Array  # mg/min transferred to liquid (negative: leaving it)
    equilibration_flow: jax.Array  # m³/h of liquid the column brings to equilibrium with the gas, at most the recirculation


def compute_removal(
    gas_inlet: GasInlet,
    oxidant: jax.Array,
    alkalinity: jax.Array,
    recirc_flow: jax.Array,
    ph: jax.Array,
    sulfide: jax.Array,
    params: ContactorParams,
) -> ContactorResult:
    """Compute H₂S removal for current conditions.

    Inputs are the inlet gas and the sump state: oxidant (mg/L), alkalinity
    (meq/L), recirculation (m³/h), pH and dissolved sulfide (mg/L).
    """
    enhancement = 1.0 + oxidant / params.oxidant_enhancement_conc + alkalinity / params.alkalinity_enhancement_conc
    gas_ratio = jnp.maximum(gas_inlet.gas_flow / params.nominal_gas_flow, 0.01)
    liquid_ratio = jnp.maximum(recirc_flow / params.nominal_recirc, 0.01)
    ntu = (
        params.ntu_ref
        * jnp.power(gas_ratio, params.gas_flow_exponent)
        * jnp.power(liquid_ratio, params.liquid_flow_exponent)
        * enhancement
        / (enhancement + params.liquid_resistance)
    )

    # mg/h of H₂S per (ppmv × m³/h) by the ideal gas law at the inlet temperature (0 °C molar volume 22.414 L/mol).
    density_mg_per_h = _H2S_MOLAR_MASS / 22.414 * 273.15 / (gas_inlet.temperature + 273.15)
    # Film at the gas temperature; equilibrium is linear in dissolved sulfide at the liquid's pH.
    slope = h2s_equilibrium_ppmv(jnp.ones_like(ph), ph, gas_inlet.temperature, params.pressure_pa)
    # Free oxidant consumes absorbed sulfide in the liquid film, so only an oxidant-free liquid builds back-pressure down the column.
    capacity_ratio = slope * gas_inlet.gas_flow * density_mg_per_h / (1000.0 * jnp.maximum(recirc_flow, 1e-9))
    stripping_factor = jnp.where(oxidant > 0.0, 0.0, capacity_ratio)
    fraction = kremser_fraction(ntu, stripping_factor)
    y_in = gas_inlet.h2s_ppm
    outlet_h2s = y_in - fraction * (y_in - slope * sulfide)
    efficiency = jnp.where(y_in > 0, 1.0 - outlet_h2s / y_in, 0.0)
    sulfide_load = (y_in - outlet_h2s) * gas_inlet.gas_flow * density_mg_per_h / 60.0

    return ContactorResult(
        removal_efficiency=efficiency,
        outlet_h2s_ppm=outlet_h2s,
        sulfide_load=sulfide_load,
        equilibration_flow=fraction * stripping_factor * recirc_flow,
    )


def kremser_fraction(ntu: jax.Array, stripping_factor: jax.Array):
    """Share of the inlet's approach to equilibrium a counter-current column achieves, (y_in - y_out)/(y_in - m x_in).

    Kremser in overall gas transfer units with S = m G / L: (1 - u)/(1 - S u) for S < 1 and (1 - u)/(S - u) for
    S > 1, u = exp(-NTU |1 - S|), tending to 1 - exp(-NTU) as the liquid flow grows and NTU/(1 + NTU) at S = 1.
    """
    gap = jnp.abs(1.0 - stripping_factor)
    near_one = gap * ntu < 1e-6
    u = jnp.exp(-ntu * gap)
    inverse_reach = jnp.where(near_one, 1.0 / ntu, gap * jnp.where(stripping_factor > 1.0, u, 1.0) / jnp.where(near_one, 1.0, -jnp.expm1(-ntu * gap)))
    return 1.0 / (inverse_reach + stripping_factor)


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
    co2_ppm: jax.Array,
    hydroxide_mol_per_m3: jax.Array,
    dissolved_co2_mol_per_m3: jax.Array,
    temperature_c: jax.Array,
    params: ContactorParams,
) -> jax.Array:
    """CO2 absorbed (mol/h) by liquid-film transfer enhanced by reaction with OH-.

    The well-mixed liquid's CO2(aq) sets a back-pressure y* by Henry's law, and the gas closes
    1 - exp(-NTU) of its gap to y*, with NTU = kL a V E Hcp R T / G; a liquid above y_in strips CO2.
    """
    temperature_k = temperature_c + 273.15
    hatta = hatta_number(
        co2_hydroxide_rate_constant_m3_per_mol_s(temperature_k),
        hydroxide_mol_per_m3,
        co2_diffusivity_m2_per_s(temperature_k),
        params.co2_liquid_film_m_per_s,
    )
    hcp = henry_hcp(_CO2_HENRY, temperature_k).value
    gas = jnp.maximum(gas_flow_m3_per_h, 1e-9)
    ntu = params.co2_transfer_m3_per_h * enhancement_factor(hatta) * hcp * GAS_CONSTANT_J_PER_MOL_K * temperature_k / gas
    back_pressure_ppm = equilibrium_partial_pressure(hcp, dissolved_co2_mol_per_m3) / params.pressure_pa * 1e6
    gas_mol_per_h = gas_flow_m3_per_h * params.pressure_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
    return gas_mol_per_h * (co2_ppm - back_pressure_ppm) * 1e-6 * -jnp.expm1(-ntu)
