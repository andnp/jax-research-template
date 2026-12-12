import jax.numpy as jnp
from process_control.controllers.cascade import CascadeParams, reset, step
from process_control.controllers.pi_controller import PIControllerParams


def test_cascade_clamps_outer_pi_output_to_inner_setpoint_bounds() -> None:
    """
    The outer PI state advances while its output is limited to the inner controller's setpoint range.
    """
    params = CascadeParams(PIControllerParams(2.0, 1.0, 0.0, 0.3, 3.0))

    state, inner_setpoint = step(reset(), jnp.asarray(0.0), jnp.asarray(10.0), params, jnp.asarray(1.0))

    assert inner_setpoint == 3.0
    assert state.integral == 0.0
