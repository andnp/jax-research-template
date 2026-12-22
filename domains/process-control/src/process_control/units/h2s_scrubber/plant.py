"""Continuous H2S scrubber plant unit for Flowsheet binding."""

from collections.abc import Mapping
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.redox import ElectrodeCalibration
from process_control.chemistry.thermo import STANDARD_PRESSURE_PA
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, StreamField
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.contract import ContinuousUnit
from process_control.units.h2s_scrubber.bulk_chlorine_decay import BulkChlorineDecayParams
from process_control.units.h2s_scrubber.chlorine_demand import FreeChlorineDemandParams
from process_control.units.h2s_scrubber.column import process_column
from process_control.units.h2s_scrubber.contactor import ContactorParams, GasInlet
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.stocks import caustic_stock, hypochlorite_stock
from process_control.units.h2s_scrubber.sump import (
    SumpReserveParams,
    absorbed_gas_load,
    active_sump_params,
    available_load,
    initial_liquor_amounts,
    initial_sump,
    makeup_and_evaporation_streams,
    reserve_exchange,
    sump_concentrations,
    sump_unit,
)
from process_control.units.h2s_scrubber.thiosulfate_oxidation import ThiosulfateOxidationParams
from process_control.units.holdup import HoldupParams
from process_control.units.residual_rate import ResidualRate, ResidualRateParams

RECIRC_FLOW = "recirc_flow"
CAUSTIC_FLOW = "caustic_flow"
BLEACH_FLOW = "bleach_flow"
CAUSTIC_ACTIVE = "caustic_active"
CAUSTIC_DEVICE = "caustic_device"
BLEACH_ACTIVE = "bleach_active"
BLEACH_DEVICE = "bleach_device"
BLEACH_PUMP_FLOW_RATES = "bleach_pump_flow_rates"
MAKEUP_FLOW = "makeup_flow"
MAKEUP_VALVE_OPEN = "makeup_valve_open"
GAS_FLOW = "gas_flow"
INLET_H2S = "inlet_h2s"
GAS_TEMPERATURE = "gas_temperature"
INLET_CO2 = "inlet_co2"
MAKEUP_ALKALINITY = "makeup_alkalinity"
CONTACTOR_SCALE = "contactor_scale"
STEP_HOURS = "step_hours"
TIME_FRACTION = "time_fraction"
CAUSTIC_MODE = "caustic_mode"
CAUSTIC_SETPOINT_WEIGHT = "caustic_setpoint_weight"
CAUSTIC_LOCAL_SETPOINT = "caustic_local_setpoint"
CAUSTIC_MANUAL_OUTPUT = "caustic_manual_output"
BLEACH_MODE = "bleach_mode"
BLEACH_LOCAL_SETPOINT = "bleach_local_setpoint"
BLEACH_MANUAL_OUTPUT = "bleach_manual_output"
STEP_COLUMN = "scrubber_step_column"


@jax_dataclass
class ScrubberLiquidParams:
    caustic_mass_fraction: float | jax.Array
    caustic_density_kg_per_l: float | jax.Array
    hypochlorite_available_cl2_g_per_l: float | jax.Array
    hypochlorite_density_kg_per_l: float
    hypochlorite_excess_naoh_g_per_l: float
    electrode: ElectrodeCalibration
    bulk_chlorine_decay: BulkChlorineDecayParams
    gas_oxidant_demand_mmol_per_m3: float
    gas_oxidant_half_saturation_mol_per_m3: float
    thiosulfate_oxidation: ThiosulfateOxidationParams
    sulfide_retained_fraction: float
    makeup_alkalinity_scale: float = 1.0
    gas_humidity_gain_g_per_m3: float = 0.0
MAKEUP_MODE = "makeup_mode"
MAKEUP_LOCAL_SETPOINT = "makeup_local_setpoint"
MAKEUP_MANUAL_OUTPUT = "makeup_manual_output"


class ScrubberPlantState(NamedTuple):
    """`sump` is the active zone; `reserve_amounts` (mol) are the inert stagnant reserve, which does not react."""

    sump: HoldupState
    temperature_c: jax.Array
    caustic_volume_l: jax.Array
    bleach_volume_l: jax.Array
    makeup_volume_l: jax.Array
    energy_kwh: jax.Array
    reserve_amounts: jax.Array


class ScrubberPlantParams(NamedTuple):
    sump: HoldupParams
    liquid: ScrubberLiquidParams
    contactor: ContactorParams
    caustic_l_per_h_per_rpm: jax.Array
    makeup_position_knots: jax.Array
    makeup_flow_knots_l_per_min: jax.Array
    energy_kwh_per_m3: jax.Array
    energy_kwh_per_l_dose: jax.Array
    reserve: SumpReserveParams = SumpReserveParams()
    residuals: tuple[ResidualRateParams, ...] = ()


class ScrubberPlantUnit(ContinuousUnit[ScrubberPlantState, ScrubberPlantParams]):
    def __init__(self, sulfate_fraction: float, residuals: tuple[ResidualRate, ...] = ()):
        self.sulfate_fraction = sulfate_fraction
        self.residuals = residuals
        self._sump, _ = sump_unit(sulfate_fraction, residuals)
        for rate in residuals:
            unknown = [name for name, _ in rate.signal_features if name not in self.input_ports]
            if unknown:
                raise ValueError(f"residual {rate.name!r} takes signal features that are not scrubber inputs: {unknown}")

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {name: PortSpec(LIQUID_SCHEMA, Phase.LIQUID) for name in ("recirculation", "overflow")}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        streams = tuple(LocalField(port, field) for port in self.outlet_ports for field in StreamField)
        return (
            EvaluationGroup(
                "streams",
                streams,
                (),
                input_names=self.input_ports,
                reads_state=True,
                diagnostic_names=(
                    "ph", "orp", "outlet_h2s", "removal_efficiency", "absorbed_co2", "speciation_converged",
                    "caustic_flow_l_h", "bleach_flow_l_h", "makeup_flow_l_min", "sump_temperature_c", "level_m",
                    "caustic_volume_l", "bleach_volume_l", "makeup_volume_l", "energy_kwh",
                    *self.ledger_rates,
                ),
            ),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (
            RECIRC_FLOW,
            CAUSTIC_FLOW,
            BLEACH_FLOW,
            CAUSTIC_ACTIVE,
            CAUSTIC_DEVICE,
            BLEACH_ACTIVE,
            BLEACH_DEVICE,
            BLEACH_PUMP_FLOW_RATES,
            MAKEUP_FLOW,
            MAKEUP_VALVE_OPEN,
            GAS_FLOW,
            INLET_H2S,
            GAS_TEMPERATURE,
            INLET_CO2,
            MAKEUP_ALKALINITY,
            CONTACTOR_SCALE,
            STEP_HOURS,
            TIME_FRACTION,
            CAUSTIC_MODE,
            CAUSTIC_SETPOINT_WEIGHT,
            CAUSTIC_LOCAL_SETPOINT,
            CAUSTIC_MANUAL_OUTPUT,
            BLEACH_MODE,
            BLEACH_LOCAL_SETPOINT,
            BLEACH_MANUAL_OUTPUT,
            MAKEUP_MODE,
            MAKEUP_LOCAL_SETPOINT,
            MAKEUP_MANUAL_OUTPUT,
            STEP_COLUMN,
        )

    @property
    def stateful(self) -> bool:
        return True

    @property
    def sampled_input_ports(self) -> tuple[str, ...]:
        return (STEP_COLUMN,)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        loads = ("mol/h",) * len(LIQUID_SCHEMA.names)
        return {
            RECIRC_FLOW: InputFieldSpec((), "m3/h"), CAUSTIC_FLOW: InputFieldSpec((), "rpm"),
            BLEACH_FLOW: InputFieldSpec((), "rpm"), CAUSTIC_ACTIVE: InputFieldSpec((), "fraction"),
            CAUSTIC_DEVICE: InputFieldSpec((), "dimensionless"), BLEACH_ACTIVE: InputFieldSpec((), "fraction"),
            BLEACH_DEVICE: InputFieldSpec((), "dimensionless"),
            BLEACH_PUMP_FLOW_RATES: InputFieldSpec((2,), ("L/h/rpm", "L/h/rpm")),
            MAKEUP_FLOW: InputFieldSpec((), "%"), MAKEUP_VALVE_OPEN: InputFieldSpec((), "fraction"),
            GAS_FLOW: InputFieldSpec((), "m3/h"), INLET_H2S: InputFieldSpec((), "ppmv"),
            GAS_TEMPERATURE: InputFieldSpec((), "degC"), INLET_CO2: InputFieldSpec((), "ppmv"),
            MAKEUP_ALKALINITY: InputFieldSpec((), "mol/m3"), CONTACTOR_SCALE: InputFieldSpec((), "dimensionless"),
            STEP_HOURS: InputFieldSpec((), "h"), TIME_FRACTION: InputFieldSpec((), "fraction"),
            CAUSTIC_MODE: InputFieldSpec((), "dimensionless"), CAUSTIC_SETPOINT_WEIGHT: InputFieldSpec((), "dimensionless"),
            CAUSTIC_LOCAL_SETPOINT: InputFieldSpec((), "pH"), CAUSTIC_MANUAL_OUTPUT: InputFieldSpec((), "rpm"),
            BLEACH_MODE: InputFieldSpec((), "dimensionless"), BLEACH_LOCAL_SETPOINT: InputFieldSpec((), "mV"),
            BLEACH_MANUAL_OUTPUT: InputFieldSpec((), "rpm"), MAKEUP_MODE: InputFieldSpec((), "dimensionless"),
            MAKEUP_LOCAL_SETPOINT: InputFieldSpec((), "L/min"), MAKEUP_MANUAL_OUTPUT: InputFieldSpec((), "%"),
            STEP_COLUMN: InputFieldSpec((len(LIQUID_SCHEMA.names) + 6,), ("pH", "mV", "ppmv", "fraction", *loads, "mol/h", "dimensionless")),
        }

    @property
    def ledger_rates(self) -> Mapping[str, str]:
        """The sump's internal feeds as signed inflows (evaporation is negative), so its volume can be closed."""
        return {f"{name}_inflow": "m3/h" for name in self._feed_names}

    def evaluate_group(
        self,
        group_name: str,
        state: ScrubberPlantState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: ScrubberPlantParams,
    ) -> GroupResult:
        del reads
        if group_name != "streams":
            raise ValueError(f"scrubber plant has no group {group_name!r}")
        liquor = sump_concentrations(state.sump, self.sulfate_fraction)
        recirculation = Stream(
            inputs[RECIRC_FLOW], liquor, state.temperature_c + 273.15, jnp.asarray(STANDARD_PRESSURE_PA), LIQUID_SCHEMA, Phase.LIQUID
        )
        feeds = self._floor_limited_feeds(
            state.sump, self._feed_streams(state, inputs, params, state.temperature_c + 273.15), self._active(params)
        )
        overflow = Stream(
            self._overflow_flow(state, feeds, params), liquor, state.temperature_c + 273.15,
            jnp.asarray(STANDARD_PRESSURE_PA), LIQUID_SCHEMA, Phase.LIQUID
        )
        column = inputs[STEP_COLUMN]
        streams = (recirculation, overflow)
        values = tuple(value for stream in streams for value in (stream.flow, stream.components, stream.temperature_k, stream.pressure_pa))
        caustic_l_h, bleach_l_h = self._dosing_flows(inputs, params)
        makeup_l_min = self._makeup_flow_l_min(state, inputs, params)
        return GroupResult(
            values,
            (
                column[0], column[1], column[2], column[3],
                column[4 + len(LIQUID_SCHEMA.names)], column[5 + len(LIQUID_SCHEMA.names)],
                caustic_l_h, bleach_l_h, makeup_l_min,
                state.temperature_c, self._level_m(state.sump.volume_m3, params),
                state.caustic_volume_l, state.bleach_volume_l, state.makeup_volume_l, state.energy_kwh,
                *(feeds[name].flow for name in self._feed_names),
            ),
        )

    def derivatives(
        self,
        state: ScrubberPlantState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: ScrubberPlantParams,
        outlets: Mapping[str, Stream],
    ) -> ScrubberPlantState:
        del inlets
        temperature_k = state.temperature_c + 273.15
        column = inputs[STEP_COLUMN]
        feeds = self._feed_streams(state, inputs, params, temperature_k)
        active = self._active(params)
        streams = self._floor_limited_feeds(state.sump, feeds, active)
        liquor = sump_concentrations(state.sump, self.sulfate_fraction)
        net_flow = sum((stream.flow for stream in streams.values()), jnp.zeros(())) - outlets["overflow"].flow
        exchange = reserve_exchange(params.reserve, net_flow, state.sump.volume_m3, liquor, state.reserve_amounts)
        sump_inputs = {
            "temperature_k": temperature_k,
            "n_absorbed": available_load(
                column[4 : 4 + len(LIQUID_SCHEMA.names)], liquor, state.sump.volume_m3, inputs[STEP_HOURS]
            ),
            **params.liquid.bulk_chlorine_decay.signals(),
            **FreeChlorineDemandParams(
                inputs[GAS_FLOW] * params.liquid.gas_oxidant_demand_mmol_per_m3 / 1000.0 / state.sump.volume_m3,
                params.liquid.gas_oxidant_half_saturation_mol_per_m3,
            ).signals(),
            **ThiosulfateOxidationParams(params.liquid.thiosulfate_oxidation.rate_m3_per_mol_h).signals(),
        }
        for rate, rate_params in zip(self.residuals, params.residuals, strict=True):
            sump_inputs |= rate_params.signals(rate)
            sump_inputs |= {name: inputs[name] for name, _ in rate.signal_features}
        sump_derivative = self._sump.derivatives(state.sump, streams, sump_inputs, active, {"overflow": outlets["overflow"]})
        sump_derivative = HoldupState(
            sump_derivative.volume_m3 - exchange.removed_flow_m3_per_h,
            sump_derivative.amount_coordinates + self._sump.chart.coordinate_rate(exchange.active_amount_rate),
        )
        total_volume_m3 = state.sump.volume_m3 / (1.0 - params.reserve.fraction)
        heat_capacity = total_volume_m3 * 998.0 * 4184.0
        heat_flow = inputs[GAS_FLOW] * STANDARD_PRESSURE_PA * 0.02897 / (8.314462618 * (inputs[GAS_TEMPERATURE] + 273.15)) * 1006.0
        temperature_rate = heat_flow * (inputs[GAS_TEMPERATURE] - state.temperature_c) / jnp.maximum(heat_capacity, 1e-9)
        caustic_l_h, bleach_l_h = self._dosing_flows(inputs, params)
        makeup_l_h = self._makeup_flow_l_min(state, inputs, params) * 60.0
        energy_rate = outlets["recirculation"].flow * params.energy_kwh_per_m3 + (
            caustic_l_h + bleach_l_h + makeup_l_h
        ) * params.energy_kwh_per_l_dose
        return ScrubberPlantState(
            sump_derivative,
            temperature_rate,
            caustic_l_h,
            bleach_l_h,
            makeup_l_h,
            energy_rate,
            exchange.reserve_amount_rate,
        )

    def project(self, state: ScrubberPlantState, params: ScrubberPlantParams) -> ScrubberPlantState:
        del params
        return state

    def sample(
        self,
        state: ScrubberPlantState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: ScrubberPlantParams,
    ) -> Mapping[str, jax.Array]:
        """Sample column loads for a first-order Lie split over the next plant step.

        Column split error scales with the plant step while feed flows stay live at each RHS stage.
        """
        del inlets
        liquor = sump_concentrations(state.sump, self.sulfate_fraction)
        column, absorbed, ph, orp, converged = self._column(state, inputs, params, liquor)
        column_signal = jnp.concatenate(
            (
                jnp.stack((ph, orp, column.removal.outlet_h2s_ppm, column.removal.removal_efficiency)),
                absorbed.load,
                jnp.stack((absorbed.co2_mol_per_h, converged.astype(jnp.float32))),
            )
        )
        return {STEP_COLUMN: column_signal}

    @staticmethod
    def _active(params: ScrubberPlantParams) -> HoldupParams:
        return active_sump_params(params.sump, params.reserve.fraction)

    def _level_m(self, volume_m3: jax.Array, params: ScrubberPlantParams) -> jax.Array:
        geometry = self._active(params).geometry
        if geometry is None:
            raise ValueError("scrubber sump requires level geometry")
        return geometry.level_m(volume_m3)

    def _column(self, state: ScrubberPlantState, inputs: Mapping[str, jax.Array], params: ScrubberPlantParams, liquor: jax.Array):
        temperature_k = state.temperature_c + 273.15
        caustic_l_h, bleach_l_h = self._dosing_flows(inputs, params)
        caustic = caustic_stock(
            params.liquid.caustic_mass_fraction, params.liquid.caustic_density_kg_per_l, temperature_k
        ).feed_stream(
            LIQUID_SCHEMA, caustic_l_h
        )
        bleach = hypochlorite_stock(
            params.liquid.hypochlorite_available_cl2_g_per_l,
            params.liquid.hypochlorite_density_kg_per_l,
            temperature_k,
            params.liquid.hypochlorite_excess_naoh_g_per_l,
        ).feed_stream(LIQUID_SCHEMA, bleach_l_h)
        recirculation = Stream(
            inputs[RECIRC_FLOW], liquor, temperature_k, jnp.asarray(STANDARD_PRESSURE_PA), LIQUID_SCHEMA, Phase.LIQUID
        )
        contactor = replace(params.contactor, transfer_multiplier=params.contactor.transfer_multiplier * inputs[CONTACTOR_SCALE])
        column = process_column(
            recirculation, caustic, bleach, GasInlet(inputs[GAS_FLOW], inputs[INLET_H2S], inputs[GAS_TEMPERATURE]),
            temperature_k, jnp.asarray(STANDARD_PRESSURE_PA), self.sulfate_fraction, contactor,
        )
        absorbed = absorbed_gas_load(
            column.removal, inputs[GAS_FLOW], column.stream.flow, inputs[INLET_CO2], column.hydroxide,
            column.dissolved_co2, column.liquor[LIQUID_SCHEMA.index("total_carbonate")], state.temperature_c,
            inputs[GAS_TEMPERATURE], contactor, state.sump.volume_m3, inputs[STEP_HOURS],
            params.liquid.sulfide_retained_fraction,
        )
        ph, orp, _alkalinity, converged = _liquor_readings(liquor, state.temperature_c, params.liquid.electrode)
        return column, absorbed, ph, orp, column.converged & converged

    def _dosing_flows(
        self, inputs: Mapping[str, jax.Array], params: ScrubberPlantParams
    ) -> tuple[jax.Array, jax.Array]:
        caustic_rpm = inputs[CAUSTIC_FLOW]
        bleach_rpm = inputs[BLEACH_FLOW]
        return (
            caustic_rpm * params.caustic_l_per_h_per_rpm[inputs[CAUSTIC_DEVICE].astype(jnp.int32)],
            bleach_rpm * inputs[BLEACH_PUMP_FLOW_RATES][inputs[BLEACH_DEVICE].astype(jnp.int32)],
        )

    def _makeup_flow_l_min(
        self, state: ScrubberPlantState, inputs: Mapping[str, jax.Array], params: ScrubberPlantParams
    ) -> jax.Array:
        del state
        flow = jnp.interp(inputs[MAKEUP_FLOW], params.makeup_position_knots, params.makeup_flow_knots_l_per_min)
        return jnp.where(inputs[MAKEUP_VALVE_OPEN] >= 0.5, flow, 0.0)

    def _feed_streams(self, state: ScrubberPlantState, inputs: Mapping[str, jax.Array], params: ScrubberPlantParams, temperature_k: jax.Array):
        caustic_l_h, bleach_l_h = self._dosing_flows(inputs, params)
        makeup_flow_l_min = self._makeup_flow_l_min(state, inputs, params)
        makeup, evaporation = makeup_and_evaporation_streams(
            makeup_flow_l_min, inputs[MAKEUP_ALKALINITY] * params.liquid.makeup_alkalinity_scale,
            temperature_k, jnp.asarray(STANDARD_PRESSURE_PA), inputs[GAS_FLOW], params.liquid.gas_humidity_gain_g_per_m3,
        )
        caustic = caustic_stock(params.liquid.caustic_mass_fraction, params.liquid.caustic_density_kg_per_l, temperature_k).feed_stream(
            LIQUID_SCHEMA, caustic_l_h
        )
        bleach = hypochlorite_stock(
            params.liquid.hypochlorite_available_cl2_g_per_l, params.liquid.hypochlorite_density_kg_per_l,
            temperature_k, params.liquid.hypochlorite_excess_naoh_g_per_l
        ).feed_stream(LIQUID_SCHEMA, bleach_l_h)
        return {"makeup": makeup, "caustic": caustic, "bleach": bleach, "evaporation": evaporation}

    @property
    def _feed_names(self) -> tuple[str, ...]:
        return ("makeup", "caustic", "bleach", "evaporation")

    def _floor_limited_feeds(self, sump: HoldupState, feeds: Mapping[str, Stream], params: HoldupParams) -> dict[str, Stream]:
        evaporation = feeds["evaporation"]
        delta = 0.01 * params.v_min_m3
        floor_scale = jnp.clip((sump.volume_m3 - params.v_min_m3) / delta, 0.0, 1.0)
        limited_evaporation = Stream(
            evaporation.flow * floor_scale,
            evaporation.components,
            evaporation.temperature_k,
            evaporation.pressure_pa,
            evaporation.schema,
            evaporation.phase,
        )
        return dict(feeds) | {"evaporation": limited_evaporation}

    def _overflow_flow(self, state: ScrubberPlantState, feeds: Mapping[str, Stream], params: ScrubberPlantParams) -> jax.Array:
        inlet_flows = jnp.stack(tuple(feeds[name].flow for name in self._sump.inlets))
        return self._sump.hydraulics(state.sump, inlet_flows, {}, self._active(params)).overflow


def initial_plant_state(
    total_volume_m3: jax.Array,
    temperature_c: jax.Array,
    sulfate_fraction: float,
    free_chlorine_mol_m3: jax.Array,
    chloride_mol_m3: jax.Array,
    excess_base_mol_m3: jax.Array,
    reserve_fraction: jax.Array | float,
) -> ScrubberPlantState:
    """Start the reserve at the active zone's liquor; `total_volume_m3` is the liquid in both zones."""
    reserve_volume_m3 = reserve_fraction * total_volume_m3
    return ScrubberPlantState(
        initial_sump(
            (1.0 - reserve_fraction) * total_volume_m3, sulfate_fraction, free_chlorine_mol_m3, chloride_mol_m3, excess_base_mol_m3
        ),
        temperature_c,
        jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0),
        initial_liquor_amounts(reserve_volume_m3, free_chlorine_mol_m3, chloride_mol_m3, excess_base_mol_m3),
    )


def _liquor_readings(liquor: jax.Array, temperature_c: jax.Array, electrode: ElectrodeCalibration):
    from process_control.units.h2s_scrubber.orp import liquor_readings
    return liquor_readings(liquor, temperature_c, electrode)

CITATION_EXCEPTION: str = 'Binds the scrubber column, sump and stream interfaces into a continuous plant unit; process laws remain in those component modules.'
