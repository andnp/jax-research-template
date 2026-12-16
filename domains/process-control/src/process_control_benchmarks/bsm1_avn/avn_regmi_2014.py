"""Regmi et al. (2014) AvN strategy transcribed from Sadowski (2015), §§3.2.3 and 4.2.3.3."""

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
from process_control.controllers import ratio
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, step_with_diagnostics
from process_control.controllers.ratio import RatioParams

AVN_SETPOINT = 0.0
DO_SETPOINT_MG_L = 1.5
MIN_AERATED_FRACTION = 0.3
MAX_AERATED_FRACTION = 1.0
# Gap-filled tuning: no matching published PI tuning was verified.
GAP_FILL_CONTROLLER = PIControllerParams(kp=0.05, ki=0.005, ff=0.65, output_min=MIN_AERATED_FRACTION, output_max=MAX_AERATED_FRACTION)
# This nitrate threshold and carbon ratio are benchmark design choices, not Regmi et al. (2014) values.
AVN_CARBON_RATIO_GAP_FILL = RatioParams((5.0 / 24.0) / 4.0, 0.0, 5.0 / 24.0)
AVN_CARBON_THRESHOLD_MG_L = 1.0

type Strategy = Callable[[Mapping[str, jax.Array], PIControllerState], tuple[dict[str, jax.Array], PIControllerState]]


def make_strategy(
    dt_hours: float = 1.0,
    carbon: RatioParams | None = None,
    nitrate_threshold_mg_l: float = 1.0,
    avn_setpoint_mg_l: float | jax.Array = AVN_SETPOINT,
    do_setpoint_mg_l: float | jax.Array = DO_SETPOINT_MG_L,
) -> Strategy:
    """Build Regmi AvN control with optional benchmark-designed nitrate-ratio carbon dosing."""

    def policy(observation: Mapping[str, jax.Array], state: PIControllerState) -> tuple[dict[str, jax.Array], PIControllerState]:
        avn_measurement = observation["s_nh4_5"] - observation["s_no2_5"] - observation["s_no3_5"]
        next_state, output = step_with_diagnostics(
            state,
            -avn_measurement,
            jnp.asarray(-avn_setpoint_mg_l),
            GAP_FILL_CONTROLLER,
            jnp.asarray(dt_hours),
        )
        carbon_flow = (
            jnp.zeros(())
            if carbon is None
            else ratio.output(jnp.maximum(observation["s_no3_2"] - nitrate_threshold_mg_l, 0.0), carbon)
        )
        return {
            "do_setpoint": jnp.asarray(do_setpoint_mg_l),
            "aerated_fraction": output.saturated,
            "carbon_flow": carbon_flow,
        }, next_state

    return policy
