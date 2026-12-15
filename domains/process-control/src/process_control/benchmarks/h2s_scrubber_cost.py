"""Operating costs of the H2S scrubber's chemical dosing and makeup water."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control.benchmarks.h2s_scrubber_objective import H2SObjectiveProfile


@dataclass(frozen=True)
class H2SOperatingCosts:
    """OPEX weight and unit prices for reagents, makeup water, and electricity."""

    weight: float = 0.12  # Preserves the prior tradeoff for 5-minute steps after integrating $/h.
    caustic_per_l: float = 0.45  # $/L (pump A: 1.008 L/h per rpm)
    bleach_per_l: float = 0.83  # $/L (bleach pumps: 1.632 L/h per rpm)
    makeup_per_l: float = 0.0014  # $/L (plant OPEX tag coefficient, 0.084 $/h per L/min ÷ 60)
    energy_per_kwh: float = 0.12  # $/kWh
    recirc_kwh_per_m3: float = 0.4  # kWh/m³ circulated (synthetic pump estimate)
    pump_kwh_per_l: float = 0.0001  # kWh/L dosed or added (synthetic pump estimate)


class H2SRewardTerms(NamedTuple):
    reward: jax.Array
    effective_target: jax.Array
    eff_penalty: jax.Array
    opex_rate: jax.Array
    opex_cost: jax.Array


def h2s_reward(
    objective: H2SObjectiveProfile,
    costs: H2SOperatingCosts,
    measured_inlet_h2s: jax.Array,
    measured_removal_efficiency: jax.Array,
    caustic_flow_l_per_h: jax.Array,
    bleach_flow_l_per_h: jax.Array,
    sensed_makeup_flow_l_per_min: jax.Array,
    dt: jax.Array,
) -> H2SRewardTerms:
    """Efficiency-penalty and OPEX reward of one H2S scrubber step."""
    target_eff = jnp.array(objective.target_efficiency)
    outlet_limit = jnp.array(objective.outlet_h2s_limit_ppm)
    eff_penalty_w = jnp.array(objective.efficiency_penalty_weight)
    cost_w = jnp.array(costs.weight)
    caustic_cost = jnp.array(costs.caustic_per_l)
    bleach_cost = jnp.array(costs.bleach_per_l)
    makeup_cost = jnp.array(costs.makeup_per_l)

    # Outlet below the limit is the same as efficiency above 1 - limit/inlet, so either meets the OR goal.
    effective_target = jnp.minimum(
        target_eff,
        1.0 - outlet_limit / jnp.maximum(measured_inlet_h2s, outlet_limit),
    )
    # Efficiency penalty (soft constraint)
    eff_deficit = jnp.maximum(effective_target - measured_removal_efficiency, 0.0)
    eff_penalty = eff_penalty_w * eff_deficit

    makeup_l_per_h = 60.0 * sensed_makeup_flow_l_per_min
    opex_rate = caustic_cost * caustic_flow_l_per_h + bleach_cost * bleach_flow_l_per_h + makeup_cost * makeup_l_per_h
    opex_cost = opex_rate * dt
    reward = -(eff_penalty + cost_w * opex_cost)
    return H2SRewardTerms(reward, effective_target, eff_penalty, opex_rate, opex_cost)
