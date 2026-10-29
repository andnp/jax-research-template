"""Reduced-order gas-liquid contactor for H₂S scrubbing.

Maps inlet gas conditions and liquid-phase chemistry to:
  - H₂S removal efficiency (negative when the liquid strips H₂S back)
  - outlet H₂S concentration
  - sulfide load transferred to the scrubbing liquid

The contactor is stateless — it's a transfer function, not a dynamic
system.  All dynamics live in the sump chemistry model.

The column is a dilute counter-current absorber against a uniform liquid
back-pressure y* (the liquid recirculates from a well-mixed sump):

  outlet = y* + (y_in - y*) · exp(-NTU)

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

    # Film at the gas temperature.
    y_star = h2s_equilibrium_ppmv(sulfide, ph, gas_inlet.temperature, params.pressure_pa)
    y_in = gas_inlet.h2s_ppm
    outlet_h2s = y_star + (y_in - y_star) * jnp.exp(-ntu)
    efficiency = jnp.where(y_in > 0, 1.0 - outlet_h2s / y_in, 0.0)

    # ── Sulfide mass transfer to liquid ───────────────────────────
    # H₂S absorbed from gas → dissolved sulfide in liquid (negative when stripped)
    # Approximate: ppmv × gas_flow → mass rate, via the ideal gas law at the
    # actual inlet temperature (not a fixed STP figure): molar volume scales
    # as T/T0 from its 0°C value 22.414 L/mol (IUPAC STP), so 1 ppmv in
    # 1 m3/h is (34.08 g/mol / 22.414 L/mol) * (273.15 K / T) mg/h of H2S —
    # 1.520 mg/h at 0°C, 1.417 mg/h at 20°C (NIST H2S molar mass, see module
    # docstring), matching the audit's correction of the prior fixed "1.43".
    h2s_molar_mass = 34.08  # g/mol
    molar_volume_stp = 22.414  # L/mol at 0°C, 101.325 kPa
    gas_temp_k = gas_inlet.temperature + 273.15
    h2s_density_factor = (h2s_molar_mass / molar_volume_stp) * (273.15 / gas_temp_k) / 60.0  # mg/min per (ppmv × m³/h)
    sulfide_load = (y_in - outlet_h2s) * gas_inlet.gas_flow * h2s_density_factor

    return ContactorResult(
        removal_efficiency=efficiency,
        outlet_h2s_ppm=outlet_h2s,
        sulfide_load=sulfide_load,
    )


def h2s_equilibrium_ppmv(
    sulfide: jax.Array,
    ph: jax.Array,
    temperature_c: jax.Array,
    pressure_pa: float | jax.Array,
) -> jax.Array:
    """Gas-phase H₂S (ppmv) in equilibrium with dissolved total sulfide (mg/L) at the liquid's pH and temperature."""
    temperature_k = temperature_c + 273.15
    log_ka1 = _H2S_KA1.evaluate(temperature_k).value
    unionized_fraction = 1.0 / (1.0 + jnp.power(10.0, ph + log_ka1))
    # mg/L equals g/m³, so this is mol/m³; sulfide is on an mg-H₂S basis like the sump's sulfide state.
    molecular_h2s = sulfide / _H2S_MOLAR_MASS * unionized_fraction
    hcp = henry_hcp(_H2S_HENRY, temperature_k).value
    partial_pressure = equilibrium_partial_pressure(hcp, molecular_h2s)
    return partial_pressure / pressure_pa * 1e6


def co2_absorption_mol_per_h(
    gas_flow_m3_per_h: jax.Array,
    co2_ppm: jax.Array,
    hydroxide_mol_per_m3: jax.Array,
    temperature_c: jax.Array,
    params: ContactorParams,
) -> jax.Array:
    """CO2 absorbed (mol/h) by liquid-film transfer enhanced by reaction with OH-.

    Above pH 9 dissolved CO2(aq) is negligible, so the liquid offers no back-pressure and the gas
    loses 1 - exp(-NTU) of its CO2, with NTU = kL a V E Hcp R T / G.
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
    inlet_mol_per_h = gas_flow_m3_per_h * params.pressure_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k) * co2_ppm * 1e-6
    return inlet_mol_per_h * (1.0 - jnp.exp(-ntu))
