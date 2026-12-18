from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.scenarios.diurnal_source import DiurnalSourceParams, DiurnalSourceState
from process_control.scenarios.diurnal_source import step as source_step
from process_control_benchmarks.chlorine.schema import chlorine_schema
from process_control_benchmarks.combined_np.config import CombinedNPConfig
from process_control_benchmarks.combined_np.model import (
    ATMOSPHERIC_PRESSURE_PA,
    Q_NO_CLARIFIER_WASTE,
    Q_RETURN,
    Q_UNDERFLOW,
    TEMPERATURE_K,
)


@jax_dataclass
class CombinedNPScenarioParams:
    mean_flow: jax.Array
    diurnal_amplitude: jax.Array
    min_flow: jax.Array
    max_flow: jax.Array
    drift_scale: jax.Array
    load_swing: jax.Array


class ScenarioAdvance(NamedTuple):
    source_state: DiurnalSourceState
    exogenous: dict[str, object]


def default_scenario_params(config: CombinedNPConfig) -> CombinedNPScenarioParams:
    return CombinedNPScenarioParams(
        mean_flow=jnp.asarray(config.mean_flow),
        diurnal_amplitude=jnp.asarray(config.diurnal_amplitude),
        min_flow=jnp.asarray(config.min_flow),
        max_flow=jnp.asarray(config.max_flow),
        drift_scale=jnp.asarray(config.drift_scale),
        load_swing=jnp.asarray(config.load_swing),
    )


def initial_exogenous(
    config: CombinedNPConfig, params: CombinedNPScenarioParams, flow: jax.Array, carbon_dose: jax.Array
) -> dict[str, object]:
    components = _influent_components(params, flow, carbon_dose)
    return _exogenous(config, flow, components)


def advance_scenario(
    config: CombinedNPConfig,
    params: CombinedNPScenarioParams,
    source_state: DiurnalSourceState,
    step_count: jax.Array,
    carbon_dose: jax.Array,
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
    next_state, _transport, flow, _demand = source_step(source_state, step_count, source_params, key, chlorine_schema())
    return ScenarioAdvance(
        next_state,
        _exogenous(config, flow, _influent_components(params, flow, carbon_dose)),
    )


def _influent_components(
    params: CombinedNPScenarioParams, flow: jax.Array, carbon_dose: jax.Array
) -> jax.Array:
    load = 1.0 + params.load_swing * (flow - params.mean_flow) / params.diurnal_amplitude
    return ASM2D_INFLUENT.at[1].add(carbon_dose).at[9].multiply(load).at[13].multiply(load)


def _exogenous(
    config: CombinedNPConfig, flow: jax.Array, components: jax.Array
) -> dict[str, object]:
    return {
        "influent": {
            "flow": flow,
            "components": components,
            "temperature_k": jnp.asarray(TEMPERATURE_K),
            "pressure_pa": jnp.asarray(ATMOSPHERIC_PRESSURE_PA),
        },
        "influent_flow": flow,
        Q_UNDERFLOW: flow * (config.return_sludge_ratio + config.waste_sludge_ratio),
        Q_RETURN: flow * config.return_sludge_ratio,
        Q_NO_CLARIFIER_WASTE: jnp.asarray(0.0),
        "temperature_k": jnp.asarray(TEMPERATURE_K),
    }
