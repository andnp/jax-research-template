from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.diurnal_source import DiurnalSourceParams, DiurnalSourceState
from process_control.scenarios.diurnal_source import step as source_step

from process_control_benchmarks.chlorine.schema import chlorine_schema
from process_control_benchmarks.reject_water.config import RejectWaterConfig
from process_control_benchmarks.reject_water.model import PRESSURE_PA, TEMPERATURE_K


@jax_dataclass
class RejectWaterScenarioParams:
    mean_flow: jax.Array
    diurnal_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    drift_scale: jax.Array
    influent_nh4: jax.Array
    reject_production: jax.Array
    reject_nh4: jax.Array


class ScenarioAdvance(NamedTuple):
    source_state: DiurnalSourceState
    exogenous: dict[str, object]


def default_scenario_params(config: RejectWaterConfig) -> RejectWaterScenarioParams:
    return RejectWaterScenarioParams(
        mean_flow=jnp.asarray(config.mean_flow),
        diurnal_amplitude=jnp.asarray(config.diurnal_amplitude),
        min_flow=jnp.asarray(config.min_flow),
        max_flow=jnp.asarray(config.max_flow),
        drift_scale=jnp.asarray(config.drift_scale),
        influent_nh4=jnp.asarray(config.influent_nh4),
        reject_production=jnp.asarray(config.reject_production),
        reject_nh4=jnp.asarray(config.reject_nh4),
    )


def exogenous(params: RejectWaterScenarioParams, main_flow: jax.Array) -> dict[str, object]:
    def stream(flow: jax.Array, ammonia: jax.Array) -> dict[str, jax.Array]:
        return {
            "flow": flow,
            "components": jnp.atleast_1d(ammonia),
            "temperature_k": jnp.asarray(TEMPERATURE_K),
            "pressure_pa": jnp.asarray(PRESSURE_PA),
        }

    return {
        "main": stream(main_flow, params.influent_nh4),
        "production": stream(params.reject_production, params.reject_nh4),
        "temperature": jnp.asarray(TEMPERATURE_K),
    }


def advance_scenario(
    config: RejectWaterConfig,
    params: RejectWaterScenarioParams,
    source_state: DiurnalSourceState,
    step_count: jax.Array,
    key: jax.Array,
) -> ScenarioAdvance:
    source_params = DiurnalSourceParams(
        mean_flow=params.mean_flow,
        diurnal_amplitude=params.diurnal_amplitude,
        min_flow=params.min_flow,
        max_flow=params.max_flow,
        demand_offset=jnp.asarray(0.0),
        flow_demand_coefficient=jnp.asarray(0.0),
        demand_noise_std=jnp.asarray(0.0),
        drift_scale=params.drift_scale,
        steps_per_day=config.steps_per_day,
    )
    next_source_state, _transport, main_flow, _demand = source_step(source_state, step_count, source_params, key, chlorine_schema())
    return ScenarioAdvance(next_source_state, exogenous(params, main_flow))
