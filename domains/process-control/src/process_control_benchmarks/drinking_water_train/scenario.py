from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_phase import diurnal_phase
from process_control.scenarios.diurnal_source import DiurnalSourceParams, DiurnalSourceState
from process_control.scenarios.diurnal_source import reset as source_reset
from process_control.scenarios.diurnal_source import step as source_step
from process_control.scenarios.sinusoidal_channel import ChannelParams, channel_step

from process_control_benchmarks.chlorine.schema import chlorine_schema
from process_control_benchmarks.drinking_water_train.config import DrinkingWaterTrainConfig
from process_control_benchmarks.drinking_water_train.model import PRESSURE_PA, TEMPERATURE_K


@jax_dataclass
class DrinkingWaterScenarioParams:
    mean_flow: jax.Array
    diurnal_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    flow_drift_scale: jax.Array
    turbidity_mean: jax.Array
    turbidity_amplitude: jax.Array
    turbidity_min: jax.Array
    turbidity_max: jax.Array
    turbidity_drift_scale: jax.Array


@jax_dataclass
class DrinkingWaterScenarioState:
    step_count: jax.Array
    source: DiurnalSourceState
    turbidity_drift: jax.Array


class ScenarioAdvance(NamedTuple):
    state: DrinkingWaterScenarioState
    exogenous: dict[str, object]
    inflow: jax.Array
    turbidity: jax.Array


def default_scenario_params(config: DrinkingWaterTrainConfig) -> DrinkingWaterScenarioParams:
    return DrinkingWaterScenarioParams(
        mean_flow=jnp.asarray(config.mean_flow),
        diurnal_amplitude=jnp.asarray(config.diurnal_amplitude),
        min_flow=jnp.asarray(config.min_flow),
        max_flow=jnp.asarray(config.max_flow),
        flow_drift_scale=jnp.asarray(config.flow_drift_scale),
        turbidity_mean=jnp.asarray(config.turbidity_mean),
        turbidity_amplitude=jnp.asarray(config.turbidity_amplitude),
        turbidity_min=jnp.asarray(config.turbidity_min),
        turbidity_max=jnp.asarray(config.turbidity_max),
        turbidity_drift_scale=jnp.asarray(config.turbidity_drift_scale),
    )


def initial_scenario_state(key: jax.Array) -> DrinkingWaterScenarioState:
    return DrinkingWaterScenarioState(
        step_count=jnp.asarray(0, dtype=jnp.int32),
        source=source_reset(key),
        turbidity_drift=jnp.asarray(0.0),
    )


def initial_exogenous(
    config: DrinkingWaterTrainConfig, params: DrinkingWaterScenarioParams
) -> dict[str, object]:
    return _exogenous(config, params.mean_flow, params.turbidity_mean)


def advance_scenario(
    config: DrinkingWaterTrainConfig,
    params: DrinkingWaterScenarioParams,
    state: DrinkingWaterScenarioState,
    key: jax.Array,
) -> ScenarioAdvance:
    source_params = DiurnalSourceParams(
        mean_flow=params.mean_flow,
        diurnal_amplitude=params.diurnal_amplitude,
        min_flow=params.min_flow,
        max_flow=params.max_flow,
        demand_offset=0.0,
        flow_demand_coefficient=0.0,
        demand_noise_std=0.0,
        drift_scale=params.flow_drift_scale,
        steps_per_day=config.steps_per_day,
    )
    source_key, turbidity_key = jax.random.split(key)
    new_source, _, inflow, _ = source_step(state.source, state.step_count, source_params, source_key, chlorine_schema())
    phase = diurnal_phase(state.step_count, config.steps_per_day, config.steps_per_day)
    turbidity_params = ChannelParams(
        mean=params.turbidity_mean,
        amplitude=params.turbidity_amplitude,
        min_value=params.turbidity_min,
        max_value=params.turbidity_max,
        drift_scale=params.turbidity_drift_scale,
        drift_clip=params.turbidity_amplitude * 2.0,
    )
    new_turbidity_drift, turbidity = channel_step(
        state.turbidity_drift,
        jnp.sin(2.0 * jnp.pi * phase),
        turbidity_params,
        turbidity_key,
    )
    next_state = DrinkingWaterScenarioState(state.step_count + 1, new_source, new_turbidity_drift)
    return ScenarioAdvance(next_state, _exogenous(config, inflow, turbidity), inflow, turbidity)


def _exogenous(
    config: DrinkingWaterTrainConfig, inflow: jax.Array, turbidity: jax.Array
) -> dict[str, object]:
    raw_tss = turbidity * config.coagulation.tss_per_turbidity
    flux = jnp.minimum(inflow / config.membrane.area, config.flux_max)
    return {
        "feed": {
            "flow": inflow,
            "components": jnp.asarray((raw_tss, config.raw_doc_mg_l, 0.0)),
            "temperature_k": jnp.asarray(TEMPERATURE_K),
            "pressure_pa": jnp.asarray(PRESSURE_PA),
        },
        "raw_turbidity": turbidity,
        "flux": flux,
        "air_scour": jnp.asarray(config.air_scour),
        "temperature_k": jnp.asarray(TEMPERATURE_K),
    }
