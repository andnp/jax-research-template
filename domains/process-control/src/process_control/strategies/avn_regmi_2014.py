"""Regmi et al. (2014) AvN strategy transcribed from Sadowski (2015), §§3.2.3 and 4.2.3.3."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, step_with_diagnostics

AVN_SETPOINT = 0.0
DO_SETPOINT_MG_L = 1.5
MIN_AERATED_FRACTION = 0.3
MAX_AERATED_FRACTION = 1.0
# Gap-filled tuning: no matching published PI tuning was verified.
GAP_FILL_CONTROLLER = PIControllerParams(kp=0.05, ki=0.005, ff=0.65, output_min=MIN_AERATED_FRACTION, output_max=MAX_AERATED_FRACTION)

type Strategy = Callable[[Mapping[str, jax.Array], PIControllerState], tuple[dict[str, jax.Array], PIControllerState]]


def make_strategy(dt_hours: float = 1.0) -> Strategy:
    def policy(observation: Mapping[str, jax.Array], state: PIControllerState) -> tuple[dict[str, jax.Array], PIControllerState]:
        avn_measurement = observation["s_nh_5"] - observation["s_no2_5"] - observation["s_no3_5"]
        next_state, output = step_with_diagnostics(state, -avn_measurement, jnp.asarray(AVN_SETPOINT), GAP_FILL_CONTROLLER, jnp.asarray(dt_hours))
        return {
            "do_setpoint": jnp.asarray(DO_SETPOINT_MG_L),
            "aerated_fraction": output.saturated,
            "carbon_flow": jnp.asarray(0.0),
        }, next_state

    return policy
