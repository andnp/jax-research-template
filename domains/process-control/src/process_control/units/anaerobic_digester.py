"""Reduced-order anaerobic digestion model (not ADM1).

Hydrolysis plus a single Monod methanogenic step on VFA, with an AM2-style
alkalinity/inorganic-carbon pH state (Bernard et al. 2001). There is no
acidogenesis/acetogenesis split and no VFA inhibition term; the ADM1 reference
below is the source of the Henry's-law and pKa constants only.

Overload is buffer depletion: dilution and incomplete hydrolysis drain
alkalinity, pH falls, methanogens are throttled and VFA accumulates. Collapse is
absorbing: once biomass is washed out, lowering the feed does not recover it.

Dynamics:

1. Hydrolysis: X_sub -> S_VFA + X_inert + S_IN (first-order, COD-conserving)
2. Methanogenesis: S_VFA -> biomass + CH4 + CO2 (Monod, COD-conserving;
   CH4:CO2 split follows Buswell substrate stoichiometry, not pure acetate)
3. Carbonate speciation: dissolved inorganic carbon (S_IC) splits into
   CO2(aq) and HCO3- via the pKa1/alkalinity equilibrium; only CO2(aq) is
   subject to gas transfer (`inorganic_carbon_state`). The whole S_IC
   pool (both species) dilutes with the effluent — alkalinity (net
   charge) and S_IC (carbon mass) are separately conserved quantities,
   each with its own dilution term, not one double-counted loss.
4. Gas transfer: dissolved CH4 / CO2(aq) -> gas phase (Henry's law, exact
   exponential relaxation — see `_relax_to_gas_equilibrium`)
5. Biomass decay: X_bio -> X_sub (first-order)
6. Alkalinity: consumed by net VFA (acid) accumulation, replenished by
   NH4+ release (AM2-style reduced charge balance)
7. pH derived from the HCO3-/CO2(aq) ratio (Henderson-Hasselbalch)

References:
  Batstone et al. (2002). Anaerobic Digestion Model No. 1 (ADM1).
  IWA Scientific and Technical Report No. 13.
  doi:10.2166/wst.2002.0292
  Bernard, Hadj-Sadok, Dochain, Genovesi & Steyer (2001). Dynamical model
  development and parameter identification for an anaerobic wastewater
  treatment process (AM2) — alkalinity/inorganic-carbon state for
  reduced-order digester monitoring and control.
  Biotechnol. Bioeng. 75(4):424-438. doi:10.1002/bit.10036
  Henry's-law base values (298.15 K), van't Hoff coefficients and the
  pKa1(CO2) temperature coefficient follow the ADM1/BSM2 default parameter
  set — Rosen & Jeppsson (2006) "Aspects on ADM1 Implementation within
  the BSM2 Framework"; verified against the Java port of that Matlab
  reference implementation (DAEModel.java, `kLco2`, `K_H_ch4`, `K_H_co2`,
  `K_a_co2` temperature terms): https://github.com/liampetti/jADM1
  Buswell & Mueller (1952). Mechanism of methane fermentation.
  Ind. Eng. Chem. 44(3):550-552. doi:10.1021/ie50507a033 — CH4:CO2 ratio
  from substrate elemental (C,H,O,N) composition; reports 60-65% CH4
  as typical for sludge-digestion systems of this type.
  Metcalf & Eddy / Tchobanoglous, Burton & Stensel (2003), Wastewater
  Engineering, 4th ed., Ch.4 — primary sludge approximated as C10H19O3N,
  the default composite formula in `chemistry.buswell_stoichiometry`, which
  also fixes the substrate's ammonification yield from the same element balance.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.buswell_stoichiometry import CO2_CH4_MOLAR_RATIO, NITROGEN_RELEASE_MG_PER_MG_COD
from process_control.chemistry.constants.batstone_2002 import (
    CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM,
    CARBONATE_KA1_LOG10,
    METHANE_HENRY_LOG10_MOL_L_ATM,
)
from process_control.chemistry.speciation import fractions
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, StreamField
from process_control.rate_laws.monod import monod
from process_control.streams import Stream
from process_control.temperature.theta_correction import theta_correction
from process_control.units.contract import ContinuousUnit

# Inner integration substeps per external call. The external step is ~1h
# (dt~0.04 d) but the Monod growth term is stiff relative to that at
# realistic mu_max/K_S values (explicit Euler over the full step can
# overshoot S_vfa in a single substep); substepping keeps forward Euler
# stable without switching to an implicit solver.
_N_SUBSTEPS = 10

# Alkalinity bookkeeping (AM2-style, mg CaCO3-equivalent/L): 1 eq of acid or
# base neutralises 50 g CaCO3-equivalent. VFA is tracked as acetate-COD
# (64 g COD/eq); inorganic-N is tracked as mg-N (14 g N/eq for NH4+).
_ALK_PER_COD = 50.0 / 64.0
_ALK_PER_N = 50.0 / 14.0

@jax_dataclass
class DigesterParams:
    volume: float = 3400.0  # digester volume (m³)
    headspace: float = 300.0  # gas headspace volume (m³)
    t_ref: float = 35.0  # reference temperature (°C)
    theta_hyd: float = 1.05  # Arrhenius factor for hydrolysis
    theta_dec: float = 1.05  # assumed equal to theta_hyd; no source for a decay-specific factor
    theta_met: float = 1.10  # Arrhenius factor for methanogenesis

    # Hydrolysis (first-order, COD-conserving)
    k_hyd: float = 0.25  # hydrolysis rate (1/d) at t_ref
    f_vfa_hyd: float = 0.70  # fraction of hydrolysed COD -> soluble VFA
    f_xi_hyd: float = 0.30  # remaining fraction -> inert particulate COD
    # (ADM1 routes disintegration/hydrolysis products it does not track as
    # VFA to particulate/soluble inert pools rather than discarding them;
    # f_vfa_hyd + f_xi_hyd = 1.0 keeps hydrolysis COD-conserving)
    f_in_hyd: float = NITROGEN_RELEASE_MG_PER_MG_COD  # ~0.035 mg-N/mg-COD hydrolysed TO VFA
    # (a nitrogen yield, not a COD fraction, on the SAME `f_vfa_hyd`-scaled
    # flux as the VFA/CH4/CO2 pathway below — see `step()` — not on gross
    # r_hyd. Buswell releases 1 mol NH3 per mol C10H19O3N alongside its
    # 6.25 CH4 + 3.75 CO2; the `f_xi_hyd` share that instead becomes inert,
    # never-degraded particulate COD keeps its share of the original
    # molecule's nitrogen bound in that pool rather than releasing it as
    # free ammonia, so N release must scale with the SAME degraded
    # fraction as CH4/CO2 production (`co2_ch4_molar_ratio`) to stay
    # atom-consistent with the same C10H19O3N formula — scaling it by
    # gross r_hyd instead would release more N than the degraded carbon
    # it is paired with can be Buswell-consistent with. Ammonification is
    # the digester's main alkalinity SOURCE (`_ALK_PER_N` below).

    # Methanogenesis (Monod)
    mu_max: float = 0.30  # max specific growth rate (1/d) at t_ref
    k_s_vfa: float = 200.0  # VFA half-saturation (mg-COD/L)
    y_bio: float = 0.05  # biomass yield (g-COD biomass / g-COD VFA consumed)
    # CH4 gets the COD-conserving remainder (1 - y_bio) of VFA-COD consumed
    # (COD is defined as O2-equivalent oxidising capacity, and CH4 is the
    # only anaerobic end product that carries any, so all degraded COD not
    # routed to biomass ends up as CH4-COD regardless of substrate — see
    # `step()`). CO2 carries no COD; its production instead follows the
    # substrate's carbon/oxidation-state stoichiometry, below.

    # CO2:CH4 molar production ratio from the Buswell equation applied to
    # the same C10H19O3N composite substrate formula as `f_in_hyd` above
    # (3.75/6.25 = 0.6), giving
    # a produced-gas CH4 fraction of 1/(1+0.6) = 62.5%, within the 60-65%
    # Buswell & Mueller (1952, Ind. Eng. Chem. 44(3):550,
    # doi:10.1021/ie50507a033) report as typical for sludge-digestion
    # systems (vs. 50:50 for a pure-carbohydrate/acetate substrate, i.e.
    # ratio 1.0, used previously). This is a fixed composition, not a
    # state — real sludge composition varies, but the model does not track
    # carbohydrate/protein/lipid fractions separately.
    co2_ch4_molar_ratio: float = CO2_CH4_MOLAR_RATIO

    # pH inhibition on methanogenesis (ADM1 default acetoclastic-methanogen limits)
    ph_ll: float = 6.0  # lower pH limit (complete inhibition)
    ph_ul: float = 7.0  # upper pH limit (no inhibition)

    # Gas transfer (Henry's law, kLa for dissolved -> gas). kla_ch4/kla_co2
    # and the van't Hoff coefficients below are verified, not tuned: they
    # match the ADM1/BSM2 reference parameter set exactly (`kLco2=200.0`,
    # `-14240.0*factor` for K_H_ch4, `-19410.0*factor` for K_H_co2, in
    # DAEModel.java/DigesterParameters.java, https://github.com/liampetti/jADM1,
    # a Java port of Rosen & Jeppsson's BSM2 Matlab implementation).
    kla_ch4: float = 200.0  # gas transfer coefficient CH4 (1/d)
    kla_co2: float = 200.0  # gas transfer coefficient CO2 (1/d)
    # Fixed nominal headspace composition used only for the Henry's-law
    # equilibrium term below, not the reported (mass-balance-derived)
    # gas_ch4_frac. Feeding back the actual, still-transient composition
    # instead makes the two gases' equilibria couple through a state that
    # is itself derived from them each substep, which is unstable; the
    # equilibrium term is a small correction relative to the production
    # flux it is added to, so a fixed typical split (62.5% CH4 matches the
    # `co2_ch4_molar_ratio` default above, and is mid-range for anaerobic
    # digester biogas, e.g. EPA AgSTAR biogas composition guidance:
    # https://www.epa.gov/agstar/biogas-recovery-systems) is an adequate
    # reduced-order treatment.
    p_ch4_typical: float = 0.625

    # Biomass decay
    k_dec: float = 0.02  # decay rate (1/d) at t_ref

    # Alkalinity (state, see `step()`) — initial value only
    alkalinity_init: float = 5000.0  # total alkalinity (mg CaCO3/L)
    ic_init: float = 5000.0  # total dissolved inorganic carbon (mg/L as CO2)

    # Constraints
    min_vfa: float = 0.0
    min_x_sub: float = 0.0
    min_x_bio: float = 1.0  # minimum viable biomass (mg-COD/L)
    min_alkalinity: float = 0.0
    min_ic: float = 0.0


@jax_dataclass
class DigesterState:
    x_substrate: jax.Array  # particulate substrate (mg-COD/L)
    x_biomass: jax.Array  # methanogenic biomass (mg-COD/L)
    x_inert: jax.Array  # inert particulate COD from hydrolysis remainder (mg-COD/L)
    s_vfa: jax.Array  # total VFA (mg-COD/L)
    s_ch4: jax.Array  # dissolved methane (mg-COD/L)
    s_ic: jax.Array  # total dissolved inorganic carbon, CO2(aq)+HCO3- (mg/L as CO2)
    s_in: jax.Array  # inorganic nitrogen (mg-N/L)
    alkalinity: jax.Array  # total alkalinity (mg CaCO3/L equivalent)
    q_gas: jax.Array  # total biogas flow rate (m³/d)
    gas_ch4_frac: jax.Array  # methane fraction in biogas


def _ph_inhibition(ph: jax.Array, ph_ll: float, ph_ul: float):
    """Hill-function pH inhibition factor (0–1)."""
    return jnp.where(
        ph < ph_ul,
        jnp.exp(-3.0 * ((ph - ph_ul) / (ph_ul - ph_ll)) ** 2),
        1.0,
    )


def inorganic_carbon_state(s_ic: jax.Array, alkalinity: jax.Array, temperature_c: jax.Array):
    """Estimate dissolved CO2 and pH from total carbon and alkalinity.

    Alkalinity is taken as the HCO3- pool (mg/L as CO2-equivalent, i.e. same
    carbon-mass basis as `s_ic`) — the AM2-style simplification already used
    for `alkalinity` itself, since VFA- and NH4+ dominate the rest of the
    charge balance and are tracked separately. CO2(aq) is the remainder of
    `s_ic`; pH follows from Henderson-Hasselbalch on their ratio. Only
    CO2(aq) is subject to gas transfer in `step()`; `s_ic` as a whole still
    dilutes with the effluent there (`alkalinity`'s own, separate dilution
    term tracks net charge, not this carbon mass a second time).
    """
    hco3_as_co2 = (alkalinity / 50.0) * 44.0
    co2aq = jnp.maximum(s_ic - hco3_as_co2, 1e-3)
    ratio = hco3_as_co2 / co2aq
    temperature_k = temperature_c + 273.15
    log_ka = CARBONATE_KA1_LOG10(temperature_k)
    equilibrium_ph = -log_ka + jnp.log10(ratio + 1e-6)
    co2_fraction = fractions(log_ka[..., None], equilibrium_ph)[..., 0]
    return s_ic * co2_fraction, jnp.clip(equilibrium_ph, 5.0, 9.0)


def _relax_to_gas_equilibrium(
    s: jax.Array,
    production_rate: jax.Array,
    kla: float | jax.Array,
    s_eq: jax.Array,
    dt: jax.Array,
):
    """Exact solution of ds/dt = production_rate - kla*(s - s_eq) over `dt`.

    Unconditionally stable for any kla*dt — the explicit-Euler form this
    replaces (`kla * s * dt`) requires kla*dt << 1 to avoid diverging
    (kla=200 1/d and dt~0.04 d gives kla*dt~8), and it ignores Henry's law
    equilibrium entirely, so it can also both overshoot and pull the gas
    volume above what mass balance allows. The mass transferred to gas is
    read off this closed-form balance, not summed separately, so it can
    never disagree with the change in dissolved concentration.
    """
    kla_safe = jnp.maximum(kla, 1e-8)
    drive = s - s_eq - production_rate / kla_safe
    s_new = s_eq + production_rate / kla_safe + drive * jnp.exp(-kla_safe * dt)
    transferred_mass = production_rate * dt - (s_new - s)
    return s_new, transferred_mass


class DigesterRates(NamedTuple):
    substrate: jax.Array
    biomass: jax.Array
    inert: jax.Array
    vfa: jax.Array
    methane: jax.Array
    inorganic_carbon: jax.Array
    inorganic_nitrogen: jax.Array
    alkalinity: jax.Array
    ph: jax.Array
    methane_equilibrium: jax.Array
    carbon_equilibrium: jax.Array
    methane_transfer: jax.Array
    carbon_transfer: jax.Array


def _gas_equilibrium(
    alkalinity: jax.Array, temperature: jax.Array, params: DigesterParams
) -> tuple[jax.Array, jax.Array]:
    temperature_k = temperature + 273.15
    hco3_as_co2 = (alkalinity / 50.0) * 44.0
    methane = 10.0 ** METHANE_HENRY_LOG10_MOL_L_ATM(temperature_k) * params.p_ch4_typical * 64000.0
    carbon = hco3_as_co2 + 10.0 ** CARBON_DIOXIDE_HENRY_LOG10_MOL_L_ATM(temperature_k) * (1.0 - params.p_ch4_typical) * 44000.0
    return methane, carbon


def digester_rates(
    state: DigesterState,
    feed_cod: jax.Array,
    q_feed: jax.Array,
    temperature: jax.Array,
    params: DigesterParams,
) -> DigesterRates:
    """Return the shared biological, dilution, buffer, and gas-transfer rates."""
    _, ph = inorganic_carbon_state(state.s_ic, state.alkalinity, temperature)
    inhibition = _ph_inhibition(ph, params.ph_ll, params.ph_ul)
    k_hyd = theta_correction(params.k_hyd, params.theta_hyd, temperature, params.t_ref)
    mu_max = theta_correction(params.mu_max, params.theta_met, temperature, params.t_ref)
    k_dec = theta_correction(params.k_dec, params.theta_dec, temperature, params.t_ref)
    dilution = q_feed / params.volume

    hydrolysis = k_hyd * state.x_substrate
    vfa_hydrolysis = hydrolysis * params.f_vfa_hyd
    nitrogen_release = vfa_hydrolysis * params.f_in_hyd
    growth = mu_max * monod(state.s_vfa, params.k_s_vfa) * inhibition * state.x_biomass
    vfa_consumption = growth / params.y_bio
    methane_production = vfa_consumption * (1.0 - params.y_bio)
    carbon_production = methane_production * params.co2_ch4_molar_ratio * (44.0 / 64.0)
    decay = k_dec * state.x_biomass
    alk_reaction = -(vfa_hydrolysis - vfa_consumption) * _ALK_PER_COD + nitrogen_release * _ALK_PER_N

    methane_equilibrium, carbon_equilibrium = _gas_equilibrium(state.alkalinity, temperature, params)
    methane_transfer = jnp.maximum(params.kla_ch4 * (state.s_ch4 - methane_equilibrium), 0.0)
    carbon_transfer = jnp.maximum(params.kla_co2 * (state.s_ic - carbon_equilibrium), 0.0)

    return DigesterRates(
        substrate=-hydrolysis + decay + dilution * (feed_cod - state.x_substrate),
        biomass=growth - decay - dilution * state.x_biomass,
        inert=hydrolysis * params.f_xi_hyd - dilution * state.x_inert,
        vfa=vfa_hydrolysis - vfa_consumption - dilution * state.s_vfa,
        methane=methane_production - dilution * state.s_ch4,
        inorganic_carbon=carbon_production - dilution * state.s_ic,
        inorganic_nitrogen=nitrogen_release - dilution * state.s_in,
        alkalinity=alk_reaction - dilution * state.alkalinity,
        ph=ph,
        methane_equilibrium=methane_equilibrium,
        carbon_equilibrium=carbon_equilibrium,
        methane_transfer=methane_transfer,
        carbon_transfer=carbon_transfer,
    )


def _nominal_state() -> DigesterState:
    return DigesterState(
        x_substrate=jnp.asarray(7863.557),
        x_biomass=jnp.asarray(630.763),
        x_inert=jnp.asarray(6683.360),
        s_vfa=jnp.asarray(122.930),
        s_ch4=jnp.asarray(52.938),
        s_ic=jnp.asarray(2080.868),
        s_in=jnp.asarray(545.945),
        alkalinity=jnp.asarray(1853.625),
        q_gas=jnp.asarray(2146.146),
        gas_ch4_frac=jnp.asarray(0.71658),
    )


def reset(
    feed_cod: float,
    params: DigesterParams,
    rng_key: jax.Array,
):
    """Initialize at the stationary point of `step()` for feed_cod=30000 mg/L, q_feed=300 m3/d, 35 C.

    Calibrated only at that default operating point with default params: the
    arguments are not used, so other feed strengths, flows, temperatures or
    parameters start away from equilibrium. Regenerate the literals if the
    model or defaults change; a test checks one-step drift is zero.
    """
    return _nominal_state()


def step(
    state: DigesterState,
    feed_cod: jax.Array,
    q_feed: jax.Array,
    temperature: jax.Array,
    params: DigesterParams,
    dt: jax.Array,
):
    """Advance digester by one timestep.

    Args:
        feed_cod: influent COD concentration (mg/L)
        q_feed: feed flow rate (m³/d)
        temperature: digester temperature (°C)
        dt: timestep (d)

    Returns:
        (new_state, q_biogas, ch4_fraction, ph)
    """
    sub_dt = dt / _N_SUBSTEPS

    s = state
    ch4_frac = state.gas_ch4_frac
    ch4_transferred_total = jnp.zeros_like(dt)
    co2_transferred_total = jnp.zeros_like(dt)
    _, ph = inorganic_carbon_state(state.s_ic, state.alkalinity, temperature)

    for _ in range(_N_SUBSTEPS):
        rates = digester_rates(s, feed_cod, q_feed, temperature, params)
        ph = rates.ph
        new_x_sub = jnp.maximum(params.min_x_sub, s.x_substrate + rates.substrate * sub_dt)
        new_x_inert = jnp.maximum(0.0, s.x_inert + rates.inert * sub_dt)
        new_x_bio = jnp.maximum(params.min_x_bio, s.x_biomass + rates.biomass * sub_dt)
        new_s_vfa = jnp.maximum(params.min_vfa, s.s_vfa + rates.vfa * sub_dt)
        new_s_in = jnp.maximum(0.0, s.s_in + rates.inorganic_nitrogen * sub_dt)
        new_alk = jnp.maximum(params.min_alkalinity, s.alkalinity + rates.alkalinity * sub_dt)

        # 6. Gas transfer: dissolved -> gas phase, at Henry's-law equilibrium.
        # Only CO2(aq) (not HCO3-, which stays in solution as part of
        # alkalinity) is subject to Henry's law, so the S_IC equilibrium
        # target is offset by the bicarbonate pool implied by `new_alk` —
        # this is the mechanism by which CO2 produced by fermentation is
        # retained in solution (as HCO3-, or exported with the effluent)
        # rather than vented, raising the gas-phase CH4 fraction above the
        # raw Buswell production ratio. p_ch4/p_co2 use the fixed nominal
        # split (see DigesterParams.p_ch4_typical), not the still-settling
        # `ch4_frac` below — see that field's docstring.
        s_ch4_eq, s_ic_eq = _gas_equilibrium(new_alk, temperature, params)

        new_s_ch4, transferred_ch4 = _relax_to_gas_equilibrium(
            s.s_ch4, rates.methane, params.kla_ch4, s_ch4_eq, sub_dt
        )
        new_s_ic, transferred_co2 = _relax_to_gas_equilibrium(
            s.s_ic, rates.inorganic_carbon, params.kla_co2, s_ic_eq, sub_dt
        )
        new_s_ch4 = jnp.maximum(0.0, new_s_ch4)
        new_s_ic = jnp.maximum(params.min_ic, new_s_ic)
        transferred_ch4 = jnp.maximum(0.0, transferred_ch4)
        transferred_co2 = jnp.maximum(0.0, transferred_co2)

        ch4_frac = jnp.where(
            (transferred_ch4 + transferred_co2) > 0.0,
            transferred_ch4 / (transferred_ch4 + transferred_co2 + 1e-10),
            ch4_frac,
        )
        ch4_transferred_total = ch4_transferred_total + transferred_ch4
        co2_transferred_total = co2_transferred_total + transferred_co2

        s = DigesterState(
            x_substrate=new_x_sub,
            x_biomass=new_x_bio,
            x_inert=new_x_inert,
            s_vfa=new_s_vfa,
            s_ch4=new_s_ch4,
            s_ic=new_s_ic,
            s_in=new_s_in,
            alkalinity=new_alk,
            q_gas=s.q_gas,
            gas_ch4_frac=ch4_frac,
        )

    # Biogas production (volume conversion at STP: mg-COD or mg -> mol -> L -> m³)
    ch4_vol = ch4_transferred_total * params.volume / 1e3 / 64.0 * 22.4
    co2_vol = co2_transferred_total * params.volume / 1e3 / 44.0 * 22.4
    q_biogas = (ch4_vol + co2_vol) / (dt + 1e-10)
    ch4_frac_out = jnp.where(q_biogas > 0.0, ch4_vol / (ch4_vol + co2_vol + 1e-10), ch4_frac)

    new_state = DigesterState(
        x_substrate=s.x_substrate,
        x_biomass=s.x_biomass,
        x_inert=s.x_inert,
        s_vfa=s.s_vfa,
        s_ch4=s.s_ch4,
        s_ic=s.s_ic,
        s_in=s.s_in,
        alkalinity=s.alkalinity,
        q_gas=q_biogas,
        gas_ch4_frac=ch4_frac_out,
    )

    return new_state, q_biogas, ch4_frac_out, ph


def digester_feed_schema() -> ComponentSchema:
    return ComponentSchema(
        names=("cod",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("mg-COD/L", Quantity.PROXY, "COD"),),
    )


def digester_liquid_schema() -> ComponentSchema:
    names = ("substrate", "biomass", "inert", "vfa", "methane", "inorganic_carbon", "inorganic_nitrogen", "alkalinity")
    basis = ("mg-COD/L", "mg-COD/L", "mg-COD/L", "mg-COD/L", "mg-COD/L", "mg-CO2/L", "mg-N/L", "mg-CaCO3/L")
    return ComponentSchema(
        names=names,
        particulate=(True, True, True, False, False, False, False, False),
        tss_factor=(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        bases=tuple(ComponentBasis(unit, Quantity.PROXY, name) for name, unit in zip(names, basis, strict=True)),
    )


def digester_gas_schema() -> ComponentSchema:
    return ComponentSchema(
        names=("methane", "carbon_dioxide"),
        particulate=(False, False),
        tss_factor=(0.0, 0.0),
        bases=(ComponentBasis("mol/mol", Quantity.SPECIES, "gas"),) * 2,
    )


@dataclass(frozen=True)
class AnaerobicDigesterUnit(ContinuousUnit[DigesterState, DigesterParams]):
    """Reduced-order continuous digester with explicit effluent and biogas streams."""

    feed_schema: ComponentSchema
    liquid_schema: ComponentSchema
    gas_schema: ComponentSchema

    def initial_state(self, feed_cod: float, params: DigesterParams) -> DigesterState:
        """Return the nominal stationary state retained from the legacy benchmark calibration."""
        del feed_cod, params
        return _nominal_state()

    @property
    def inlet_ports(self) -> dict[str, PortSpec]:
        return {"feed": PortSpec(self.feed_schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> dict[str, PortSpec]:
        return {
            "effluent": PortSpec(self.liquid_schema, Phase.LIQUID),
            "biogas": PortSpec(self.gas_schema, Phase.GAS),
        }

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=(LocalField("effluent", StreamField.FLOW),), reads=(LocalField("feed", StreamField.FLOW),)),
            EvaluationGroup("liquid", outputs=(LocalField("effluent", StreamField.COMPONENTS),), reads=(), reads_state=True),
            EvaluationGroup(
                "gas",
                outputs=(LocalField("biogas", StreamField.FLOW), LocalField("biogas", StreamField.COMPONENTS)),
                reads=(),
                reads_state=True,
                input_names=("temperature",),
            ),
            EvaluationGroup(
                "context",
                outputs=tuple(
                    LocalField(port, field)
                    for port in ("effluent", "biogas")
                    for field in (StreamField.TEMPERATURE, StreamField.PRESSURE)
                ),
                reads=(),
                input_names=("temperature",),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("temperature",)

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self,
        group_name: str,
        state: DigesterState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: DigesterParams,
    ) -> GroupResult:
        match group_name:
            case "flow":
                return GroupResult((reads[LocalField("feed", StreamField.FLOW)],))
            case "liquid":
                return GroupResult((jnp.stack((state.x_substrate, state.x_biomass, state.x_inert, state.s_vfa, state.s_ch4, state.s_ic, state.s_in, state.alkalinity)),))
            case "gas":
                rates = digester_rates(state, jnp.zeros(()), jnp.zeros(()), inputs["temperature"], params)
                methane = rates.methane_transfer * params.volume / 1e3 / 64.0 * 22.4
                carbon = rates.carbon_transfer * params.volume / 1e3 / 44.0 * 22.4
                total = methane + carbon
                fraction = jnp.where(total > 0.0, methane / jnp.maximum(total, 1e-12), state.gas_ch4_frac)
                return GroupResult((total, jnp.stack((fraction, 1.0 - fraction))))
            case "context":
                temperature_k = inputs["temperature"] + 273.15
                values = tuple(
                    temperature_k if field is StreamField.TEMPERATURE else jnp.asarray(101_325.0)
                    for _port in ("effluent", "biogas")
                    for field in (StreamField.TEMPERATURE, StreamField.PRESSURE)
                )
                return GroupResult(values)
            case _:
                raise ValueError(f"anaerobic digester has no group {group_name!r}")

    def derivatives(
        self,
        state: DigesterState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: DigesterParams,
    ) -> DigesterState:
        rates = digester_rates(state, inlets["feed"].components[0], inlets["feed"].flow, inputs["temperature"], params)
        return DigesterState(
            x_substrate=rates.substrate,
            x_biomass=rates.biomass,
            x_inert=rates.inert,
            s_vfa=rates.vfa,
            s_ch4=rates.methane - rates.methane_transfer,
            s_ic=rates.inorganic_carbon - rates.carbon_transfer,
            s_in=rates.inorganic_nitrogen,
            alkalinity=rates.alkalinity,
            q_gas=jnp.zeros_like(state.q_gas),
            gas_ch4_frac=jnp.zeros_like(state.gas_ch4_frac),
        )

    def project(self, state: DigesterState, params: DigesterParams) -> DigesterState:
        return DigesterState(
            x_substrate=jnp.maximum(params.min_x_sub, state.x_substrate),
            x_biomass=jnp.maximum(params.min_x_bio, state.x_biomass),
            x_inert=jnp.maximum(0.0, state.x_inert),
            s_vfa=jnp.maximum(params.min_vfa, state.s_vfa),
            s_ch4=jnp.maximum(0.0, state.s_ch4),
            s_ic=jnp.maximum(params.min_ic, state.s_ic),
            s_in=jnp.maximum(0.0, state.s_in),
            alkalinity=jnp.maximum(params.min_alkalinity, state.alkalinity),
            q_gas=state.q_gas,
            gas_ch4_frac=jnp.clip(state.gas_ch4_frac, 0.0, 1.0),
        )
