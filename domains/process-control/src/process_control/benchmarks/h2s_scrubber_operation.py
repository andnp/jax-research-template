"""Plant operation the H2S controllers do not choose, replayed or held constant."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.benchmarks.h2s_scrubber_drives import PUMP_DEVICE_NAMES

if TYPE_CHECKING:
    from process_control.benchmarks.h2s_scrubber import H2SScrubberConfig


@jax_dataclass
class ScrubberOperation:
    """Per-step plant operation the controllers do not choose, replayed or held constant.

    Each chemical's pump flags mark which of its A/B dosing pumps runs; with none running, nothing is dosed. Each
    loop (caustic, bleach, makeup) follows its logged mode: the agent's setpoint, its local setpoint, or a manual output.
    The contactor's H2S transfer units scale with the packing's condition, which maintenance and fouling change; the pH
    PI's setpoint kick may differ between those regimes, and a bleach pump's flow per rpm may change between them too.
    """

    caustic_pumps: jax.Array  # (steps, 2) running flags
    bleach_pumps: jax.Array
    modes: jax.Array  # (steps, 3) mode codes
    local_setpoints: jax.Array  # (steps, 3)
    manual_outputs: jax.Array  # (steps, 3) pump rpm, pump rpm, valve %
    contactor_ntu_scale: jax.Array  # (steps,) multiplier on the configured H2S transfer units
    caustic_setpoint_weight: jax.Array  # (steps,) the pH PI's proportional setpoint weight
    bleach_pump_flow_l_per_h_per_rpm: jax.Array  # (steps, 2) pumps A and B


@jax_dataclass
class MakeupWater:
    """Per-step makeup-water quality, replayed or held at the configured constant."""

    alkalinity_mol_per_m3: jax.Array  # (steps,) bicarbonate, entering with sodium


def constant_operation(config: H2SScrubberConfig) -> ScrubberOperation:
    """The configured pumps, modes and local setpoints at every step; manual loops hold their feed-forward output."""

    def running(device: str):
        return jnp.array([[name == device for name in PUMP_DEVICE_NAMES]])

    return ScrubberOperation(
        caustic_pumps=running(config.caustic.device),
        bleach_pumps=running(config.bleach.device),
        modes=jnp.array([[config.caustic.selector_mode, config.bleach.selector_mode, config.makeup.selector_mode]], dtype=jnp.int32),
        local_setpoints=jnp.array([[config.caustic.setpoint.operator, config.bleach.setpoint.operator, config.makeup.setpoint.operator]]),
        manual_outputs=jnp.array([[config.caustic.controller.ff, config.bleach.controller.ff, config.makeup.controller.ff]]),
        contactor_ntu_scale=jnp.ones(1),
        caustic_setpoint_weight=jnp.array([config.caustic.controller.setpoint_weight]),
        bleach_pump_flow_l_per_h_per_rpm=jnp.array([config.bleach.flow_l_per_h_per_rpm]),
    )
