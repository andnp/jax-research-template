"""Benchmark NH4-to-DO cascade with explicitly gap-filled PI gains."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
from process_control.controllers.cascade import CascadeParams
from process_control.controllers.cascade import step as cascade_step
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState

NH4_TARGET_MG_L = 1.0
DO_MIN_MG_L = 0.3
DO_MAX_MG_L = 3.0
GAP_FILL_CONTROLLER = PIControllerParams(kp=0.2, ki=0.02, ff=1.5, output_min=DO_MIN_MG_L, output_max=DO_MAX_MG_L)

type Strategy = Callable[[Mapping[str, jax.Array], PIControllerState], tuple[dict[str, jax.Array], PIControllerState]]


def make_strategy(
    dt_hours: float = 1.0,
    nh4_target_mg_l: float | jax.Array = NH4_TARGET_MG_L,
    carbon_flow: float | jax.Array = 0.0,
) -> Strategy:
    """Build the NH4-to-DO cascade used by the BSM1-AvN benchmark arms."""
    controller = CascadeParams(GAP_FILL_CONTROLLER)

    def policy(observation: Mapping[str, jax.Array], state: PIControllerState) -> tuple[dict[str, jax.Array], PIControllerState]:
        nh4 = observation["s_nh4_5"]
        next_state, do_setpoint = cascade_step(state, -nh4, jnp.asarray(-nh4_target_mg_l), controller, jnp.asarray(dt_hours))
        return {
            "do_setpoint": do_setpoint,
            "aerated_fraction": jnp.asarray(1.0),
            "carbon_flow": jnp.asarray(carbon_flow),
        }, next_state

    return policy
