from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control_benchmarks.dewatering.config import DewateringConfig
from process_control_benchmarks.dewatering.model import ATMOSPHERIC_PRESSURE_PA, TEMPERATURE_K


@jax_dataclass
class DewateringScenarioParams:
    feed_tss_mean: jax.Array
    feed_tss_amplitude: jax.Array
    feed_tss_min: jax.Array
    feed_tss_max: jax.Array
    feed_tss_drift_scale: jax.Array
    q_in_mean: jax.Array
    q_in_amplitude: jax.Array
    q_in_min: jax.Array
    q_in_max: jax.Array
    q_in_drift_scale: jax.Array
    q_in_drift_clip: jax.Array
    polymer_demand_drift_scale: jax.Array
    polymer_demand_clip: jax.Array


@jax_dataclass
class DewateringScenarioState:
    step_count: jax.Array
    tss_drift: jax.Array
    q_drift: jax.Array
    log_polymer_demand: jax.Array


class ScenarioAdvance(NamedTuple):
    state: DewateringScenarioState
    exogenous: dict[str, object]
    feed_tss: jax.Array
    inflow: jax.Array


def default_scenario_params(config: DewateringConfig) -> DewateringScenarioParams:
    return DewateringScenarioParams(
        feed_tss_mean=jnp.asarray(config.feed_tss_mean),
        feed_tss_amplitude=jnp.asarray(config.feed_tss_amplitude),
        feed_tss_min=jnp.asarray(config.feed_tss_min),
        feed_tss_max=jnp.asarray(config.feed_tss_max),
        feed_tss_drift_scale=jnp.asarray(config.feed_tss_drift_scale),
        q_in_mean=jnp.asarray(config.q_in_mean),
        q_in_amplitude=jnp.asarray(config.q_in_amplitude),
        q_in_min=jnp.asarray(config.q_in_min),
        q_in_max=jnp.asarray(config.q_in_max),
        q_in_drift_scale=jnp.asarray(config.q_in_drift_scale),
        q_in_drift_clip=jnp.asarray(config.q_in_drift_clip),
        polymer_demand_drift_scale=jnp.asarray(config.polymer_demand_drift_scale),
        polymer_demand_clip=jnp.asarray(config.polymer_demand_clip),
    )


def initial_scenario_state() -> DewateringScenarioState:
    return DewateringScenarioState(jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))


def exogenous(feed_tss: jax.Array, inflow: jax.Array, polymer_demand: jax.Array) -> dict[str, object]:
    return {
        "feed": {
            "flow": inflow,
            "components": jnp.atleast_1d(feed_tss),
            "temperature_k": jnp.asarray(TEMPERATURE_K),
            "pressure_pa": jnp.asarray(ATMOSPHERIC_PRESSURE_PA),
        },
        "polymer_demand": polymer_demand,
        "temperature": jnp.asarray(TEMPERATURE_K),
    }


def initial_exogenous(params: DewateringScenarioParams) -> dict[str, object]:
    return exogenous(params.feed_tss_mean, params.q_in_mean, jnp.asarray(1.0))


def advance_scenario(
    config: DewateringConfig,
    params: DewateringScenarioParams,
    state: DewateringScenarioState,
    key: jax.Array,
) -> ScenarioAdvance:
    t = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
    tss_params = ChannelParams(
        mean=params.feed_tss_mean,
        amplitude=params.feed_tss_amplitude,
        min_value=params.feed_tss_min,
        max_value=params.feed_tss_max,
        drift_scale=params.feed_tss_drift_scale,
        drift_clip=params.feed_tss_amplitude,
    )
    flow_params = ChannelParams(
        mean=params.q_in_mean,
        amplitude=params.q_in_amplitude,
        min_value=params.q_in_min,
        max_value=params.q_in_max,
        drift_scale=params.q_in_drift_scale,
        drift_clip=params.q_in_drift_clip,
    )
    keys = jax.random.split(key, 3)
    tss_drift, feed_tss = channel_step(state.tss_drift, jnp.sin(2.0 * jnp.pi * t), tss_params, keys[0])
    q_drift, inflow = channel_step(state.q_drift, jnp.cos(2.0 * jnp.pi * t), flow_params, keys[1])
    log_demand = jnp.clip(
        state.log_polymer_demand + jax.random.normal(keys[2]) * params.polymer_demand_drift_scale,
        -params.polymer_demand_clip,
        params.polymer_demand_clip,
    )
    next_state = DewateringScenarioState(state.step_count + 1, tss_drift, q_drift, log_demand)
    demand = jnp.exp(log_demand)
    return ScenarioAdvance(next_state, exogenous(feed_tss, inflow, demand), feed_tss, inflow)
