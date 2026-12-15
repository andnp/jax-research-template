from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step
from process_control_benchmarks.membrane_fouling.config import MembraneFoulingConfig


@jax_dataclass
class MembraneScenarioParams:
    feed_flow: jax.Array
    feed_tss_mean: jax.Array
    feed_tss_amplitude: jax.Array
    feed_tss_min: jax.Array
    feed_tss_max: jax.Array
    feed_tss_drift_scale: jax.Array
    feed_tss_drift_clip: jax.Array


@jax_dataclass
class MembraneScenarioState:
    step_count: jax.Array
    tss_drift: jax.Array


class ScenarioAdvance(NamedTuple):
    state: MembraneScenarioState
    exogenous: dict[str, object]
    feed_tss: jax.Array
    demand: jax.Array


def default_scenario_params(config: MembraneFoulingConfig) -> MembraneScenarioParams:
    return MembraneScenarioParams(
        feed_flow=jnp.asarray(config.feed_flow),
        feed_tss_mean=jnp.asarray(config.feed_tss_mean),
        feed_tss_amplitude=jnp.asarray(config.feed_tss_amplitude),
        feed_tss_min=jnp.asarray(config.feed_tss_min),
        feed_tss_max=jnp.asarray(config.feed_tss_max),
        feed_tss_drift_scale=jnp.asarray(config.feed_tss_drift_scale),
        feed_tss_drift_clip=jnp.asarray(config.feed_tss_drift_clip),
    )


def initial_scenario_state() -> MembraneScenarioState:
    return MembraneScenarioState(jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0.0))


def exogenous(params: MembraneScenarioParams, feed_tss: jax.Array) -> dict[str, object]:
    return {
        "feed": {
            "flow": params.feed_flow,
            "components": jnp.atleast_1d(feed_tss),
            "temperature_k": jnp.asarray(293.15),
            "pressure_pa": jnp.asarray(101_325.0),
        }
    }


def initial_exogenous(params: MembraneScenarioParams) -> dict[str, object]:
    return exogenous(params, params.feed_tss_mean)


def advance_scenario(
    config: MembraneFoulingConfig,
    params: MembraneScenarioParams,
    state: MembraneScenarioState,
    key: jax.Array,
) -> ScenarioAdvance:
    phase = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
    channel = ChannelParams(
        mean=params.feed_tss_mean,
        amplitude=params.feed_tss_amplitude,
        min_value=params.feed_tss_min,
        max_value=params.feed_tss_max,
        drift_scale=params.feed_tss_drift_scale,
        drift_clip=params.feed_tss_drift_clip,
    )
    tss_drift, feed_tss = channel_step(state.tss_drift, jnp.sin(2.0 * jnp.pi * phase), channel, key)
    demand_fraction = config.demand_mean + config.demand_amplitude * jnp.sin(2.0 * jnp.pi * phase - jnp.pi / 2.0)
    demand = config.flux_max * config.membrane.area * demand_fraction
    next_state = MembraneScenarioState(state.step_count + 1, tss_drift)
    return ScenarioAdvance(next_state, exogenous(params, feed_tss), feed_tss, demand)
