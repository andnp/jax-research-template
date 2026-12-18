from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.demand_model import compute_demand
from process_control.components import ComponentSchema
from process_control.disturbances.types import AMMONIA_N, DEMAND, FREE_CHLORINE, ORGANICS, TURBIDITY
from process_control.fields import Phase
from process_control.kinetics import ZERO_CELSIUS
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.drift import random_walk_step
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control.streams import Stream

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


@dataclass(frozen=True)
class DiurnalSourceParams:
    mean_flow: float | jax.Array
    diurnal_amplitude: float | jax.Array
    min_flow: float | jax.Array
    max_flow: float | jax.Array
    demand_offset: float | jax.Array
    flow_demand_coefficient: float | jax.Array
    demand_noise_std: float | jax.Array
    drift_scale: float | jax.Array
    steps_per_day: int
    base_ammonia: float = DIURNAL_BASE_AMMONIA
    base_organics: float = DIURNAL_BASE_ORGANICS
    base_turbidity: float = DIURNAL_BASE_TURBIDITY


@jax_dataclass
class DiurnalSourceState:
    flow_drift: jax.Array
    demand_drift: jax.Array

    @staticmethod
    def create() -> "DiurnalSourceState":
        return DiurnalSourceState(
            flow_drift=jnp.array(0.0),
            demand_drift=jnp.array(0.0),
        )


def reset(rng_key: jax.Array) -> DiurnalSourceState:
    return DiurnalSourceState.create()


def step(
    state: DiurnalSourceState,
    step_count: jax.Array,
    params: DiurnalSourceParams,
    rng_key: jax.Array,
    schema: ComponentSchema,
) -> tuple[DiurnalSourceState, Stream, jax.Array, jax.Array]:
    k1, k2, k3 = jax.random.split(rng_key, 3)

    # Flow channel: double-harmonic diurnal waveform (sin + cos)
    t = diurnal_phase(step_count, params.steps_per_day, params.steps_per_day)
    diurnal_signal = jnp.sin(2.0 * jnp.pi * t) + jnp.cos(4.0 * jnp.pi * t)

    flow_channel = ChannelParams(
        mean=params.mean_flow,
        amplitude=params.diurnal_amplitude / 2.0,
        min_value=params.min_flow,
        max_value=params.max_flow,
        drift_scale=params.drift_scale,
        drift_clip=params.diurnal_amplitude / 2.0,
    )
    new_flow_drift, flow = channel_step(
        state.flow_drift,
        diurnal_signal,
        flow_channel,
        k1,
    )

    # Demand composition (drift-only, no sinusoidal pattern)
    new_demand_drift = jnp.clip(
        random_walk_step(state.demand_drift, k2, params.drift_scale, DIURNAL_DEMAND_WALK_SCALE),
        -DIURNAL_DEMAND_DRIFT_LIMIT,
        DIURNAL_DEMAND_DRIFT_LIMIT,
    )

    demand_noise = jax.random.normal(k3) * params.demand_noise_std

    ammonia = params.base_ammonia + new_demand_drift * DIURNAL_AMMONIA_PER_DEMAND_DRIFT
    organics = params.base_organics + params.flow_demand_coefficient * flow
    turbidity = params.base_turbidity + new_demand_drift * DIURNAL_TURBIDITY_PER_DEMAND_DRIFT + demand_noise
    demand = compute_demand(ammonia, organics, turbidity) + params.demand_offset

    new_state = DiurnalSourceState(flow_drift=new_flow_drift, demand_drift=new_demand_drift)
    values = {
        FREE_CHLORINE: jnp.array(0.0),
        DEMAND: demand,
        AMMONIA_N: ammonia,
        TURBIDITY: turbidity,
        ORGANICS: organics,
    }
    unknown = [name for name in schema.names if name not in values]
    if unknown:
        raise ValueError(f"diurnal source supplies {sorted(values)}; schema names {unknown} have no value")
    stream = Stream(
        flow=flow,
        components=jnp.stack([values[name] for name in schema.names]),
        temperature_k=jnp.array(DIURNAL_TEMPERATURE_C) + ZERO_CELSIUS,
        pressure_pa=jnp.asarray(DIURNAL_PRESSURE_PA),
        schema=schema,
        phase=Phase.LIQUID,
    )
    return new_state, stream, flow, demand
