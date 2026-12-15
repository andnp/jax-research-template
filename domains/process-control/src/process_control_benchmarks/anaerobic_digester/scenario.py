import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step

from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig


@jax_dataclass
class AnaerobicDigesterScenarioParams:
    feed_cod_mean: jax.Array
    feed_cod_amplitude: jax.Array
    feed_cod_min: jax.Array
    feed_cod_max: jax.Array
    feed_cod_drift_scale: jax.Array


@jax_dataclass
class AnaerobicDigesterScenarioState:
    step_count: jax.Array
    feed_cod_drift: jax.Array


def default_scenario_params(config: AnaerobicDigesterConfig) -> AnaerobicDigesterScenarioParams:
    return AnaerobicDigesterScenarioParams(
        jnp.asarray(config.feed_cod_mean),
        jnp.asarray(config.feed_cod_amplitude),
        jnp.asarray(config.feed_cod_min),
        jnp.asarray(config.feed_cod_max),
        jnp.asarray(config.feed_cod_drift_scale),
    )


def initial_scenario_state() -> AnaerobicDigesterScenarioState:
    return AnaerobicDigesterScenarioState(jnp.asarray(0, jnp.int32), jnp.asarray(0.0))


def initial_exogenous(params: AnaerobicDigesterScenarioParams) -> dict[str, jax.Array]:
    return {"feed_cod": params.feed_cod_mean}


def advance_scenario(
    config: AnaerobicDigesterConfig,
    params: AnaerobicDigesterScenarioParams,
    state: AnaerobicDigesterScenarioState,
    key: jax.Array,
) -> tuple[AnaerobicDigesterScenarioState, dict[str, jax.Array], jax.Array]:
    phase = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
    channel_params = ChannelParams(
        mean=params.feed_cod_mean,
        amplitude=params.feed_cod_amplitude,
        min_value=params.feed_cod_min,
        max_value=params.feed_cod_max,
        drift_scale=params.feed_cod_drift_scale,
        drift_clip=params.feed_cod_amplitude,
    )
    drift, feed_cod = channel_step(state.feed_cod_drift, jnp.sin(2.0 * jnp.pi * phase), channel_params, key)
    next_state = AnaerobicDigesterScenarioState(state.step_count + 1, drift)
    return next_state, {"feed_cod": feed_cod}, feed_cod
