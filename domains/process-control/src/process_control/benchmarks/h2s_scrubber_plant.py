"""One process step of the H2S scrubber plant: dosed recirculation through the column, then the sump and its heat balance."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from process_control.chemistry.thermo import STANDARD_PRESSURE_PA
from process_control.fields import Phase
from process_control.integration_records import AdvanceResult
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemandParams
from process_control.units.h2s_scrubber.column import ScrubberColumnResult, process_column
from process_control.units.h2s_scrubber.contactor import GasInlet
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.stocks import caustic_stock, hypochlorite_stock
from process_control.units.h2s_scrubber.sump import (
    ScrubberAbsorbedLoad,
    absorbed_gas_load,
    advance_sump,
    heat_balance,
    makeup_and_evaporation_streams,
)

if TYPE_CHECKING:
    from process_control.benchmarks.h2s_scrubber import H2SDynamicParams, H2SScrubberConfig

class PlantStep(NamedTuple):
    column: ScrubberColumnResult
    absorbed: ScrubberAbsorbedLoad
    sump_advance: AdvanceResult[HoldupState]
    sump_temperature_c: jax.Array
    sump_overflow: jax.Array


def advance_plant(
    config: H2SScrubberConfig,
    dynamic: H2SDynamicParams,
    sump_state: HoldupState,
    sump_temperature_c: jax.Array,
    liquor: jax.Array,
    caustic_flow: jax.Array,
    mixed_bleach_flow: jax.Array,
    makeup_flow: jax.Array,
    gas_flow: jax.Array,
    h2s_ppm: jax.Array,
    gas_temperature: jax.Array,
    contactor_ntu_scale: jax.Array,
    makeup_alkalinity: jax.Array,
    inlet_co2_ppm: jax.Array,
    recirc_flow: jax.Array,
    dt: jax.Array,
) -> PlantStep:
    liquid_temperature_k = sump_temperature_c + 273.15
    pressure_pa = jnp.array(STANDARD_PRESSURE_PA)
    caustic_stream = caustic_stock(
        dynamic.liquid.caustic_mass_fraction, dynamic.liquid.caustic_density_kg_per_l, liquid_temperature_k
    ).feed_stream(LIQUID_SCHEMA, caustic_flow)
    bleach_stream = hypochlorite_stock(
        dynamic.liquid.hypochlorite_available_cl2_g_per_l,
        dynamic.liquid.hypochlorite_density_kg_per_l,
        liquid_temperature_k,
        dynamic.liquid.hypochlorite_excess_naoh_g_per_l,
    ).feed_stream(LIQUID_SCHEMA, mixed_bleach_flow)
    recirculation_stream = Stream(recirc_flow, liquor, liquid_temperature_k, pressure_pa, LIQUID_SCHEMA, Phase.LIQUID)
    # Dosing is injected on the recirculation pump discharge, so the column sees the reacted mixture.
    gas_inlet = GasInlet(gas_flow=gas_flow, h2s_ppm=h2s_ppm, temperature=gas_temperature)
    # The packing condition acts on the one bed, so it scales H2S and CO2 transfer alike.
    contactor = replace(dynamic.contactor, transfer_multiplier=dynamic.contactor.transfer_multiplier * contactor_ntu_scale)
    column = process_column(
        recirculation_stream,
        caustic_stream,
        bleach_stream,
        gas_inlet,
        liquid_temperature_k,
        pressure_pa,
        config.sulfate_fraction,
        contactor,
    )
    contactor_liquor = column.liquor
    contactor_hydroxide = column.hydroxide
    dissolved_co2 = column.dissolved_co2
    contactor_result = column.removal
    makeup_stream, evaporation_stream = makeup_and_evaporation_streams(
        makeup_flow,
        makeup_alkalinity,
        liquid_temperature_k,
        pressure_pa,
        gas_flow,
        dynamic.liquid.gas_humidity_gain_g_per_m3,
    )
    absorbed = absorbed_gas_load(
        contactor_result,
        gas_flow,
        column.stream.flow,
        inlet_co2_ppm,
        contactor_hydroxide,
        dissolved_co2,
        contactor_liquor[LIQUID_SCHEMA.index("total_carbonate")],
        sump_temperature_c,
        gas_temperature,
        contactor,
        sump_state.volume_m3,
        dt,
        dynamic.liquid.sulfide_retained_fraction,
    )
    sump = advance_sump(
        sump_state,
        {"makeup": makeup_stream, "caustic": caustic_stream, "bleach": bleach_stream, "evaporation": evaporation_stream},
        absorbed.load,
        sump_temperature_c,
        dynamic.sump,
        dt,
        config.sump.substeps,
        config.sulfate_fraction,
        dynamic.liquid.bulk_chlorine_decay,
        FreeChlorineDemandParams(
            gas_flow * dynamic.liquid.gas_oxidant_demand_mmol_per_m3 / 1000.0 / sump_state.volume_m3,
            dynamic.liquid.gas_oxidant_half_saturation_mol_per_m3,
        ),
        dynamic.liquid.thiosulfate_oxidation,
    )
    new_sump = sump.state
    new_sump_temperature, sump_overflow = heat_balance(
        gas_flow,
        gas_temperature,
        sump_temperature_c,
        sump_state.volume_m3,
        sump_state.volume_m3,
        new_sump.volume_m3,
        makeup_stream.flow,
        caustic_stream.flow,
        bleach_stream.flow,
        evaporation_stream.flow,
        dt,
    )
    return PlantStep(column, absorbed, sump, new_sump_temperature, sump_overflow)
