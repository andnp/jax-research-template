"""Variable-volume scrubber sump; air Cp follows Engineering ToolBox, with standard liquid-water heat capacity.

Evaporation fades linearly to zero over 1% of `v_min_m3` above the configured wet floor. Volumes below that
floor are outside the model's valid state; the omitted evaporation is an approximation error accumulated in
that narrow band, not an operator service shortfall.
"""

from collections.abc import Mapping
from dataclasses import replace
from functools import cache, partial
from math import pi
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K, STANDARD_PRESSURE_PA
from process_control.citations import Citation
from process_control.fields import CONTEXT_TEMPERATURE, Phase, PrescribedContext
from process_control.flowsheet import advance_unit
from process_control.inventory import HoldupState, reconstruct
from process_control.streams import Stream
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecay, BulkChlorineDecayParams
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemand, FreeChlorineDemandParams
from process_control.units.h2s_scrubber.column import relaxation_average
from process_control.units.h2s_scrubber.contactor import ContactorParams, ContactorResult, co2_absorption_mol_per_h
from process_control.units.h2s_scrubber.hypochlorite_self_decomposition import HypochloriteSelfDecomposition
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.sulfide_oxidation import oxidation
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidation, ThiosulfateOxidationParams
from process_control.units.holdup import HoldupParams, HoldupTolerance, VariableHoldup, holdup_policy, load_signal
from process_control.units.hydraulics import LevelGeometry, RectangularWeir
from process_control.units.residual_rate import ResidualRate

_AIR_KG_PER_MOL = 0.02897
_WATER_G_PER_M3 = 1e6
_AIR_CP_J_PER_KG_K = 1006.0
_WATER_HEAT_CAPACITY_J_PER_M3_K = 998.0 * 4184.0
_H2S_G_PER_MOL = 34.08
_SULFIDE = LIQUID_SCHEMA.index("total_sulfide")
_THIOSULFATE = LIQUID_SCHEMA.index("thiosulfate")
_CARBONATE = LIQUID_SCHEMA.index("total_carbonate")
_SODIUM = LIQUID_SCHEMA.index("sodium")
# Tapering faster than 20 rates per plant step would leave RK4's stability region at 16 substeps.
_STRIPPING_TAPER = 0.05
_NO_DECAY = BulkChlorineDecayParams()
_NO_DEMAND = FreeChlorineDemandParams()
_NO_THIOSULFATE_OXIDATION = ThiosulfateOxidationParams()


def sump_params(
    min_level_m: float,
    geometry: LevelGeometry,
    overflow_crest_m: float,
    overflow_pipe_diameter_m: float,
    overflow_discharge_coefficient: float,
) -> HoldupParams:
    return HoldupParams(
        v_min_m3=geometry.volume_m3(min_level_m),
        geometry=geometry,
        weir=RectangularWeir(
            crest_m=overflow_crest_m,
            width_m=pi * overflow_pipe_diameter_m,
            discharge_coefficient=overflow_discharge_coefficient,
        ),
    )


@jax_dataclass
class ActiveZoneGeometry:
    """Level of the active zone, whose volume is the total volume less the reserve's share at the same level."""

    total: LevelGeometry
    active_fraction: jax.Array | float

    def level_m(self, volume_m3: jax.Array) -> jax.Array:
        return self.total.level_m(volume_m3 / self.active_fraction)

    def volume_m3(self, level_m: jax.Array | float) -> jax.Array:
        return self.active_fraction * self.total.volume_m3(level_m)


def active_sump_params(params: HoldupParams, reserve_fraction: jax.Array | float) -> HoldupParams:
    """Holdup params for the active zone, whose wet floor and level follow the total liquid volume."""
    if params.geometry is None:
        raise ValueError("scrubber sump requires level geometry")
    active_fraction = 1.0 - reserve_fraction
    return replace(
        params,
        v_min_m3=active_fraction * params.v_min_m3,
        geometry=ActiveZoneGeometry(params.geometry, active_fraction),
    )


@jax_dataclass
class SumpReserveParams:
    """Stagnant reserve plan-area fraction and exchange rate (m³/h); gas-side terms keep the active volume."""

    fraction: jax.Array | float = 0.0
    exchange_m3_per_h: jax.Array | float = 0.0


class ReserveExchange(NamedTuple):
    removed_flow_m3_per_h: jax.Array
    active_amount_rate: jax.Array
    reserve_amount_rate: jax.Array


def reserve_exchange(
    reserve: SumpReserveParams,
    net_flow_m3_per_h: jax.Array,
    active_volume_m3: jax.Array,
    active_concentrations: jax.Array,
    reserve_amounts: jax.Array,
) -> ReserveExchange:
    """Level-following and exchange transfers between the active zone and the inert stagnant reserve.

    The reserve takes its plan-area share of the net volume change, carrying active liquor when filling and
    reserve liquor when draining; exchange is off while the reserve has no volume.
    """
    fraction = reserve.fraction
    reserve_volume = fraction / (1.0 - fraction) * active_volume_m3
    has_reserve = reserve_volume > 0.0
    reserve_concentrations = reserve_amounts / jnp.where(has_reserve, reserve_volume, 1.0)
    exchange_flow = jnp.where(has_reserve, reserve.exchange_m3_per_h, 0.0)
    level_flow = fraction * net_flow_m3_per_h
    carried = jnp.where(level_flow > 0.0, active_concentrations, reserve_concentrations)
    active_rate = exchange_flow * (reserve_concentrations - active_concentrations) - level_flow * carried
    return ReserveExchange(level_flow, active_rate, -active_rate)


@cache
def sump_unit(sulfate_fraction: float, residuals: tuple[ResidualRate, ...] = ()):
    unit = VariableHoldup(
        LIQUID_SCHEMA,
        ("makeup", "caustic", "bleach", "evaporation"),
        (),
        "overflow",
        sources=(BulkChlorineDecay(), HypochloriteSelfDecomposition(), FreeChlorineDemand(), ThiosulfateOxidation(), *residuals),
        chart=oxidation(sulfate_fraction),
        loads=("absorbed",),
        context=PrescribedContext(pressure_pa=STANDARD_PRESSURE_PA),
    )
    # Float32 inventories of tens of mol cannot locate the oxidant/sulfide crossing to the default 1e-9 mol.
    return unit, holdup_policy(unit, HoldupTolerance(time_h=1e-6, amount=1e-5), ("thiosulfate",))


def absorbed_load(sulfide_mol_per_h: ArrayLike, co2_mol_per_h: ArrayLike, retained_fraction: ArrayLike) -> jax.Array:
    retained = retained_fraction * jnp.maximum(sulfide_mol_per_h, 0.0)
    return (
        jnp.zeros(len(LIQUID_SCHEMA.names))
        .at[_SULFIDE]
        .set(sulfide_mol_per_h - retained)
        .at[_THIOSULFATE]
        .set(retained / 2.0)
        .at[_CARBONATE]
        .set(co2_mol_per_h)
    )


def available_load(load: jax.Array, concentrations: jax.Array, volume_m3: jax.Array, step_h: jax.Array) -> jax.Array:
    """Taper each held stripping load over the last `_STRIPPING_TAPER` of what it would strip in the step.

    The loads are sampled at the step start, so another sink could otherwise empty the liquor before the step ends.
    """
    taper = _STRIPPING_TAPER * jnp.maximum(-load, 0.0) * step_h / volume_m3
    strips = taper > 0.0
    available = jnp.clip(concentrations / jnp.where(strips, taper, 1.0), 0.0, 1.0)
    return load * jnp.where(strips, available, 1.0)


class ScrubberAbsorbedLoad(NamedTuple):
    load: jax.Array
    co2_mol_per_h: jax.Array


def absorbed_gas_load(
    contactor: ContactorResult,
    gas_flow: jax.Array,
    recirc_flow_m3_per_h: jax.Array,
    co2_ppm: jax.Array,
    hydroxide_mol_per_m3: jax.Array,
    dissolved_co2_mol_per_m3: jax.Array,
    carbonate_mol_per_m3: jax.Array,
    liquid_temperature_c: jax.Array,
    gas_temperature_c: jax.Array,
    params: ContactorParams,
    sump_volume_m3: jax.Array,
    dt: jax.Array,
    retained_fraction: ArrayLike,
) -> ScrubberAbsorbedLoad:
    sulfide_load = contactor.sulfide_load * relaxation_average(contactor.equilibration_flow / sump_volume_m3 * dt)
    co2_inputs = (gas_flow, recirc_flow_m3_per_h, co2_ppm, hydroxide_mol_per_m3)
    unbacked_co2 = co2_absorption_mol_per_h(*co2_inputs, jnp.zeros(()), liquid_temperature_c, gas_temperature_c, params)
    backed_co2 = co2_absorption_mol_per_h(*co2_inputs, dissolved_co2_mol_per_m3, liquid_temperature_c, gas_temperature_c, params)
    cancelled_per_co2 = unbacked_co2 - co2_absorption_mol_per_h(
        *co2_inputs, jnp.ones(()), liquid_temperature_c, gas_temperature_c, params
    )
    co2_equilibration_flow = cancelled_per_co2 * dissolved_co2_mol_per_m3 / jnp.maximum(carbonate_mol_per_m3, 1e-12)
    absorbed_co2 = backed_co2 * relaxation_average(co2_equilibration_flow / sump_volume_m3 * dt)
    load = absorbed_load(sulfide_load * 60.0 / 1000.0 / _H2S_G_PER_MOL, absorbed_co2, retained_fraction)
    return ScrubberAbsorbedLoad(load, absorbed_co2)


def makeup_and_evaporation_streams(
    makeup_flow_l_per_min: jax.Array,
    makeup_alkalinity_mol_per_m3: jax.Array,
    temperature_k: jax.Array,
    pressure_pa: jax.Array,
    gas_flow_m3_per_h: jax.Array,
    humidity_gain_g_per_m3: ArrayLike,
) -> tuple[Stream, Stream]:
    makeup = Stream(
        makeup_flow_l_per_min * (60.0 / 1000.0),
        jnp.zeros(len(LIQUID_SCHEMA.names))
        .at[_SODIUM]
        .set(makeup_alkalinity_mol_per_m3)
        .at[_CARBONATE]
        .set(makeup_alkalinity_mol_per_m3),
        temperature_k,
        pressure_pa,
        LIQUID_SCHEMA,
        Phase.LIQUID,
    )
    evaporation = Stream(
        -gas_flow_m3_per_h * humidity_gain_g_per_m3 / _WATER_G_PER_M3,
        jnp.zeros(len(LIQUID_SCHEMA.names)),
        temperature_k,
        pressure_pa,
        LIQUID_SCHEMA,
        Phase.LIQUID,
    )
    return makeup, evaporation


def sump_concentrations(sump: HoldupState, sulfate_fraction: float) -> jax.Array:
    return reconstruct(oxidation(sulfate_fraction), sump).concentrations


def initial_liquor_amounts(
    volume_m3: jax.Array | float,
    free_chlorine_mol_per_m3: ArrayLike,
    chloride_mol_per_m3: ArrayLike,
    excess_base_mol_per_m3: ArrayLike,
) -> jax.Array:
    concentrations = {
        "sodium": free_chlorine_mol_per_m3 + chloride_mol_per_m3 + excess_base_mol_per_m3,
        "chloride": chloride_mol_per_m3,
        "free_chlorine": free_chlorine_mol_per_m3,
    }
    return jnp.array([concentrations.get(name, 0.0) for name in LIQUID_SCHEMA.names]) * volume_m3


def initial_sump(
    volume_m3: jax.Array | float,
    sulfate_fraction: float,
    free_chlorine_mol_per_m3: ArrayLike,
    chloride_mol_per_m3: ArrayLike,
    excess_base_mol_per_m3: ArrayLike,
) -> HoldupState:
    amounts = initial_liquor_amounts(volume_m3, free_chlorine_mol_per_m3, chloride_mol_per_m3, excess_base_mol_per_m3)
    return HoldupState(jnp.asarray(volume_m3), oxidation(sulfate_fraction).coordinates(amounts))


@partial(jax.jit, static_argnames=("substeps", "sulfate_fraction"))
def advance_sump(
    sump: HoldupState,
    inlets: Mapping[str, Stream],
    absorbed_mol_per_h: jax.Array,
    temperature_c: jax.Array,
    params: HoldupParams,
    dt: jax.Array,
    substeps: int,
    sulfate_fraction: float,
    decay: BulkChlorineDecayParams = _NO_DECAY,
    demand: FreeChlorineDemandParams = _NO_DEMAND,
    thiosulfate: ThiosulfateOxidationParams = _NO_THIOSULFATE_OXIDATION,
):
    inputs = {
        CONTEXT_TEMPERATURE: temperature_c + 273.15,
        load_signal("absorbed"): absorbed_mol_per_h,
        **decay.signals(),
        **demand.signals(),
        **thiosulfate.signals(),
    }
    unit, policy = sump_unit(sulfate_fraction)
    return advance_unit(unit, sump, inlets, inputs, params, dt, substeps, policy)


def heat_balance(
    gas_flow: jax.Array,
    gas_temperature_c: jax.Array,
    sump_temperature_c: jax.Array,
    sump_volume_m3: jax.Array,
    previous_volume_m3: jax.Array,
    new_volume_m3: jax.Array,
    makeup_flow_m3_per_h: jax.Array,
    caustic_flow_m3_per_h: jax.Array,
    bleach_flow_m3_per_h: jax.Array,
    evaporation_flow_m3_per_h: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    heat_flow = (
        gas_flow
        * STANDARD_PRESSURE_PA
        * _AIR_KG_PER_MOL
        / (GAS_CONSTANT_J_PER_MOL_K * (gas_temperature_c + 273.15))
        * _AIR_CP_J_PER_KG_K
    )
    heat_decay = jnp.exp(-heat_flow / (sump_volume_m3 * _WATER_HEAT_CAPACITY_J_PER_M3_K) * dt)
    new_temperature_c = gas_temperature_c + (sump_temperature_c - gas_temperature_c) * heat_decay
    inflow_m3 = (makeup_flow_m3_per_h + caustic_flow_m3_per_h + bleach_flow_m3_per_h + evaporation_flow_m3_per_h) * dt
    overflow_m3 = jnp.maximum(previous_volume_m3 + inflow_m3 - new_volume_m3, 0.0)
    return new_temperature_c, overflow_m3
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Engineering ToolBox',),
        year=None,
        title='Specific heat of air',
        venue='Engineering ToolBox',
        url='https://www.engineeringtoolbox.com/air-specific-heat-capacity-d_705.html',
        note='Air heat capacity used in the sump energy inventory; web reference checked 2026.',
    ),
    Citation(
        authors=('NIST',),
        year=1997,
        title='NIST Chemistry WebBook, SRD 69: Thermophysical Properties of Fluid Systems',
        venue='NIST Standard Reference Database 69',
        url='https://webbook.nist.gov/chemistry/fluid/',
        note='Standard liquid-water heat-capacity basis.',
    ),
    Citation(
        authors=('Cholette, A.', 'Cloutier, L.'),
        year=1959,
        title='Mixing efficiency determinations for continuous flow systems',
        venue='The Canadian Journal of Chemical Engineering',
        doi='10.1002/cjce.5450370305',
        note='Active-plus-stagnant-reserve mixing model for the scrubber sump.',
    ),
)
