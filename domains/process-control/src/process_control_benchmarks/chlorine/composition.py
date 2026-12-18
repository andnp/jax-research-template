"""Chlorine water-quality convention: influent composition, demand pool and disturbance effects."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.demand_model import BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO
from process_control.disturbances.generator import DisturbanceEffects
from process_control.disturbances.types import rain_storm_flow
from process_control.fields import Phase
from process_control.kinetics import ZERO_CELSIUS
from process_control.scenarios.diurnal_source import DiurnalFlowParams, DiurnalFlowState
from process_control.scenarios.diurnal_source import step as flow_step
from process_control.scenarios.drift import random_walk_step
from process_control.streams import Stream
from process_control_benchmarks.chlorine.schema import chlorine_schema

FREE_CHLORINE = "free_chlorine"
DEMAND = "demand"
AMMONIA_N = "ammonia_n"
TURBIDITY = "turbidity"
ORGANICS = "organics"

DIURNAL_TEMPERATURE_C = 20.0
DIURNAL_PRESSURE_PA = 101_325.0
DIURNAL_BASE_AMMONIA = 0.3
DIURNAL_BASE_ORGANICS = 2.0
DIURNAL_BASE_TURBIDITY = 5.0
DIURNAL_DEMAND_DRIFT_LIMIT = 0.25
DIURNAL_AMMONIA_PER_DEMAND_DRIFT = 0.5
DIURNAL_TURBIDITY_PER_DEMAND_DRIFT = 2.0
DIURNAL_DEMAND_WALK_SCALE = 0.1
# The finite exogenous interface uses a six-sigma envelope for this unbounded Gaussian channel; the two-sided
# normal tail is about 2e-9 per sample, and a tail sample is intentionally rejected by the model validity check.
DIURNAL_DEMAND_NOISE_BOUND_SIGMAS = 6.0
DEMAND_SLUG_AMMONIA_PER_MAGNITUDE = 0.1
DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE = 2.0
DEMAND_SLUG_ORGANICS_PER_MAGNITUDE = 0.5
RAIN_STORM_AMMONIA_PER_MAGNITUDE = 0.2
RAIN_STORM_TURBIDITY_PER_MAGNITUDE = 15.0
RAIN_STORM_ORGANICS_PER_MAGNITUDE = 0.3


def compute_demand(ammonia: jax.Array, organics: jax.Array, turbidity: jax.Array) -> jax.Array:
    """Chlorine (mg Cl2/L) demand pool from influent constituents (mg/L, mg/L, NTU).

    The ammonia coefficient is the breakpoint ratio from the SDK chemistry module. The organics (0.5) and
    turbidity (0.02) coefficients are reduced-order placeholders, not calibrated to a specific source water.
    """
    return ammonia * BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO + organics * 0.5 + turbidity * 0.02


@dataclass(frozen=True)
class DemandCompositionParams:
    demand_offset: float | jax.Array
    flow_demand_coefficient: float | jax.Array
    demand_noise_std: float | jax.Array


@jax_dataclass
class ChlorineInfluentState:
    flow: DiurnalFlowState
    demand_drift: jax.Array

    @staticmethod
    def create() -> "ChlorineInfluentState":
        return ChlorineInfluentState(flow=DiurnalFlowState.create(), demand_drift=jnp.array(0.0))


def reset_influent(rng_key: jax.Array) -> ChlorineInfluentState:
    return ChlorineInfluentState.create()


def influent_step(
    state: ChlorineInfluentState,
    step_count: jax.Array,
    flow_params: DiurnalFlowParams,
    composition: DemandCompositionParams,
    rng_key: jax.Array,
) -> tuple[ChlorineInfluentState, Stream]:
    _, k2, k3 = jax.random.split(rng_key, 3)
    new_flow_state, flow = flow_step(state.flow, step_count, flow_params, rng_key)

    # Demand composition (drift-only, no sinusoidal pattern)
    new_demand_drift = jnp.clip(
        random_walk_step(state.demand_drift, k2, flow_params.drift_scale, DIURNAL_DEMAND_WALK_SCALE),
        -DIURNAL_DEMAND_DRIFT_LIMIT,
        DIURNAL_DEMAND_DRIFT_LIMIT,
    )
    demand_noise = jax.random.normal(k3) * composition.demand_noise_std

    ammonia = DIURNAL_BASE_AMMONIA + new_demand_drift * DIURNAL_AMMONIA_PER_DEMAND_DRIFT
    organics = DIURNAL_BASE_ORGANICS + composition.flow_demand_coefficient * flow
    turbidity = DIURNAL_BASE_TURBIDITY + new_demand_drift * DIURNAL_TURBIDITY_PER_DEMAND_DRIFT + demand_noise
    demand = compute_demand(ammonia, organics, turbidity) + composition.demand_offset

    stream = Stream(
        flow=flow,
        components=jnp.stack([jnp.array(0.0), demand, ammonia, turbidity, organics]),
        temperature_k=jnp.array(DIURNAL_TEMPERATURE_C) + ZERO_CELSIUS,
        pressure_pa=jnp.asarray(DIURNAL_PRESSURE_PA),
        schema=chlorine_schema(),
        phase=Phase.LIQUID,
    )
    return ChlorineInfluentState(flow=new_flow_state, demand_drift=new_demand_drift), stream


def _component(stream: Stream, name: str) -> jax.Array:
    return stream.components[stream.schema.index(name)]


def _with_components(stream: Stream, updates: dict[str, jax.Array]) -> Stream:
    components = jnp.stack(
        [
            updates[name] if name in updates else stream.components[index]
            for index, name in enumerate(stream.schema.names)
        ]
    )
    return replace(stream, components=components)


def demand_slug(stream: Stream, magnitude: jax.Array) -> Stream:
    ammonia = _component(stream, AMMONIA_N) + magnitude * DEMAND_SLUG_AMMONIA_PER_MAGNITUDE
    turbidity = _component(stream, TURBIDITY) + magnitude * DEMAND_SLUG_TURBIDITY_PER_MAGNITUDE
    organics = _component(stream, ORGANICS) + magnitude * DEMAND_SLUG_ORGANICS_PER_MAGNITUDE
    return _with_components(
        stream,
        {
            AMMONIA_N: ammonia,
            TURBIDITY: turbidity,
            ORGANICS: organics,
            DEMAND: compute_demand(ammonia, organics, turbidity),
        },
    )


def rain_storm(stream: Stream, magnitude: jax.Array) -> Stream:
    flow = stream.flow
    new_flow = rain_storm_flow(flow, magnitude)
    safe_new_flow = jax.numpy.where(new_flow == 0.0, 1.0, new_flow)
    dilution_factor = jax.numpy.where(new_flow == 0.0, 1.0, flow / safe_new_flow)
    ammonia = _component(stream, AMMONIA_N) * dilution_factor + magnitude * RAIN_STORM_AMMONIA_PER_MAGNITUDE
    turbidity = _component(stream, TURBIDITY) + magnitude * RAIN_STORM_TURBIDITY_PER_MAGNITUDE
    organics = _component(stream, ORGANICS) * dilution_factor + magnitude * RAIN_STORM_ORGANICS_PER_MAGNITUDE
    diluted = _with_components(
        stream,
        {
            FREE_CHLORINE: _component(stream, FREE_CHLORINE) * dilution_factor,
            AMMONIA_N: ammonia,
            TURBIDITY: turbidity,
            ORGANICS: organics,
            DEMAND: compute_demand(ammonia, organics, turbidity),
        },
    )
    return replace(diluted, flow=new_flow)


CHLORINE_DISTURBANCE_EFFECTS = DisturbanceEffects(demand_slug=demand_slug, rain_storm=rain_storm)
