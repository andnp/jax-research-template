from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.disturbances.generator import DisturbanceState, advance_disturbances, apply_disturbances
from process_control.kinetics import ZERO_CELSIUS
from process_control.scenarios.diurnal_source import DiurnalFlowParams
from process_control_benchmarks.chlorine.composition import (
    CHLORINE_DISTURBANCE_EFFECTS,
    DIURNAL_TEMPERATURE_C,
    ChlorineInfluentState,
    DemandCompositionParams,
    influent_step,
)
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.schema import chlorine_schema


@jax_dataclass
class ChlorineScenarioParams:
    mean_flow: jax.Array
    diurnal_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    demand_offset: jax.Array
    flow_demand_coefficient: jax.Array
    demand_noise_std: jax.Array
    drift_scale: jax.Array


class ScenarioAdvance(NamedTuple):
    source_state: ChlorineInfluentState
    disturbance_state: DisturbanceState
    exogenous: dict[str, dict[str, jax.Array]]


def initial_exogenous(params: ChlorineScenarioParams) -> dict[str, dict[str, jax.Array]]:
    zero = jnp.asarray(0.0)
    return {
        "influent": {
            "flow": zero,
            "components": jnp.zeros((len(chlorine_schema().names),)),
            "temperature_k": jnp.asarray(DIURNAL_TEMPERATURE_C + ZERO_CELSIUS),
            "pressure_pa": jnp.asarray(101_325.0),
        }
    }


def advance_scenario(
    config: ChlorineBenchmarkConfig,
    params: ChlorineScenarioParams,
    source_state: ChlorineInfluentState,
    disturbance_state: DisturbanceState,
    step_count: jax.Array,
    key: jax.Array,
) -> ScenarioAdvance:
    flow_params = DiurnalFlowParams(
        mean_flow=params.mean_flow,
        diurnal_amplitude=params.diurnal_amplitude,
        min_flow=params.min_flow,
        max_flow=params.max_flow,
        drift_scale=params.drift_scale,
        steps_per_day=config.steps_per_day,
    )
    composition = DemandCompositionParams(
        demand_offset=params.demand_offset,
        flow_demand_coefficient=params.flow_demand_coefficient,
        demand_noise_std=params.demand_noise_std,
    )
    next_source_state, stream = influent_step(source_state, step_count, flow_params, composition, key)
    next_disturbance_state, _ = advance_disturbances(
        disturbance_state,
        config.disturbance_specs,
        jax.random.fold_in(key, 1),
        arrival_weight=stream.flow / params.mean_flow,
        max_arrival_weight=max(config.max_flow / config.mean_flow, 1e-6),
    )
    stream = apply_disturbances(next_disturbance_state, stream, CHLORINE_DISTURBANCE_EFFECTS)
    exogenous: dict[str, dict[str, jax.Array]] = {
        "influent": {
            "flow": stream.flow,
            "components": stream.components,
            "temperature_k": stream.temperature_k,
            "pressure_pa": stream.pressure_pa,
        }
    }
    return ScenarioAdvance(next_source_state, next_disturbance_state, exogenous)


def default_scenario_params(config: ChlorineBenchmarkConfig) -> ChlorineScenarioParams:
    return ChlorineScenarioParams(
        mean_flow=jnp.asarray(config.mean_flow),
        diurnal_amplitude=jnp.asarray(config.diurnal_amplitude),
        min_flow=jnp.asarray(config.min_flow),
        max_flow=jnp.asarray(config.max_flow),
        demand_offset=jnp.asarray(config.demand_offset),
        flow_demand_coefficient=jnp.asarray(config.flow_demand_coefficient),
        demand_noise_std=jnp.asarray(config.demand_noise_std),
        drift_scale=jnp.asarray(config.drift_scale),
    )
