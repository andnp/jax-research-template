"""Synthetic inlet gas scenario for the identified scrubber."""

from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.gas_source import GasSourceParams, GasSourceState
from process_control.scenarios.gas_source import reset as reset_gas
from process_control.scenarios.gas_source import step as step_gas
from process_control_benchmarks.h2s_scrubber.config import H2S_SCENARIO_CONTRACTS, H2SScrubberConfig


@jax_dataclass
class H2SScrubberScenarioState:
    step_count: jax.Array
    gas: GasSourceState


def initial_scenario_state(key: jax.Array) -> H2SScrubberScenarioState:
    return H2SScrubberScenarioState(jnp.asarray(0, dtype=jnp.int32), reset_gas(key))


def _gas_params(config: H2SScrubberConfig) -> GasSourceParams:
    scenario = H2S_SCENARIO_CONTRACTS[config.scenario]
    return replace(
        config.gas_source,
        steps_per_day=config.steps_per_day,
        load_shift_step=scenario.load_shift_step,
        load_shift_multiplier=scenario.load_shift_multiplier,
    )


def initial_exogenous(config: H2SScrubberConfig) -> dict[str, jax.Array]:
    return {
        "recirc_flow": jnp.asarray(config.recirc_flow),
        "caustic_active": jnp.asarray(config.caustic_active),
        "caustic_device": jnp.asarray(("A", "B").index(config.caustic.device)),
        "bleach_active": jnp.asarray(config.bleach_active),
        "bleach_device": jnp.asarray(("A", "B").index(config.bleach.device)),
        "bleach_pump_flow_rates": jnp.asarray(config.bleach.flow_l_per_h_per_rpm),
        "caustic_mode": jnp.asarray(config.caustic.selector_mode),
        "caustic_setpoint_weight": jnp.asarray(config.caustic.controller.setpoint_weight),
        "caustic_local_setpoint": jnp.asarray(config.caustic.setpoint.operator),
        "caustic_manual_output": jnp.asarray(config.caustic.controller.ff),
        "bleach_mode": jnp.asarray(config.bleach.selector_mode),
        "bleach_local_setpoint": jnp.asarray(config.bleach.setpoint.operator),
        "bleach_manual_output": jnp.asarray(config.bleach.controller.ff),
        "makeup_mode": jnp.asarray(config.makeup.selector_mode),
        "makeup_local_setpoint": jnp.asarray(config.makeup.setpoint.operator),
        "makeup_manual_output": jnp.asarray(config.makeup.controller.ff),
        "gas_flow": jnp.asarray(config.gas_source.mean_gas_flow),
        "inlet_h2s": jnp.asarray(config.gas_source.mean_h2s_ppm),
        "gas_temperature": jnp.asarray(config.synthetic_gas_temperature_c),
        "inlet_co2": jnp.asarray(config.inlet_co2_ppm),
        "makeup_alkalinity": jnp.asarray(config.makeup_alkalinity_mol_per_m3),
        "contactor_scale": jnp.asarray(1.0),
        "step_hours": jnp.asarray(config.dt),
        "time_fraction": jnp.asarray(0.0),
    }


def advance_scenario(
    config: H2SScrubberConfig,
    state: H2SScrubberScenarioState,
    key: jax.Array,
) -> tuple[H2SScrubberScenarioState, dict[str, jax.Array]]:
    gas_state, gas_flow, h2s_ppm = step_gas(state.gas, state.step_count, _gas_params(config), key)
    step_count = state.step_count + 1
    exogenous = initial_exogenous(config) | {
        "gas_flow": gas_flow,
        "inlet_h2s": h2s_ppm,
        "time_fraction": (step_count % config.steps_per_day) / config.steps_per_day,
    }
    return H2SScrubberScenarioState(step_count, gas_state), exogenous
