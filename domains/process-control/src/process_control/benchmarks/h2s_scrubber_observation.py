"""The H2S scrubber benchmark's normalised observation vector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from process_control.scenarios.diurnal_phase import diurnal_phase

if TYPE_CHECKING:
    from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig, H2SScrubberState


def observe(
    config: H2SScrubberConfig,
    plant: H2SScrubberState,
    inlet_h2s: jax.Array,
    outlet_h2s: jax.Array,
    gas_flow: jax.Array,
    removal_eff: jax.Array,
) -> jax.Array:
    ph_scale = jnp.array(config.caustic.setpoint.high - config.caustic.setpoint.low)
    orp_scale = jnp.array(config.bleach.setpoint.high - config.bleach.setpoint.low)
    level_scale = jnp.array(config.sump.level_max_m)
    h2s_scale = jnp.array(config.gas_source.mean_h2s_ppm * 2.0)
    flow_scale = jnp.array(config.gas_source.mean_gas_flow)
    steps_per_day = jnp.array(config.steps_per_day, dtype=jnp.float32)
    day_frac = diurnal_phase(plant.step_count, config.steps_per_day, steps_per_day)
    return jnp.array(
        [
            plant.caustic_loop.sensor.reading / ph_scale,  # sensed pH ÷ pH setpoint span
            plant.bleach_loop.sensor.reading / orp_scale,  # sensed ORP ÷ ORP setpoint span
            config.sump.geometry.level_m(plant.sump.volume_m3) / level_scale,  # sump level ÷ max sump level
            inlet_h2s / h2s_scale,  # inlet H₂S ÷ (2 × mean inlet H₂S ppm)
            outlet_h2s / h2s_scale,  # outlet H₂S ÷ (2 × mean inlet H₂S ppm)
            gas_flow / flow_scale,  # gas flow ÷ mean gas flow
            removal_eff,  # removal efficiency, already 0–1
            plant.caustic_loop.actuator_output / config.caustic.controller.output_max,  # caustic output ÷ its max
            plant.bleach_loop.actuator_output / config.bleach.controller.output_max,  # bleach output ÷ its max
            plant.makeup_loop.sensor.reading / config.makeup.flow_max_l_per_min,  # sensed makeup flow ÷ makeup flow max
            plant.sump_temperature_c / 50.0,  # sump temperature ÷ 50 °C
            day_frac,  # fraction of the day elapsed (step ÷ steps per day)
        ]
    )
