import jax.numpy as jnp
from process_control.controllers.pi_controller import PIControllerState
from process_control.strategies.nh4_do_cascade import make_strategy


def test_ammonia_cascade_raises_do_setpoint_for_high_effluent_ammonia() -> None:
    """
    A high NH₄ observation raises the bounded DO setpoint and returns all three benchmark actions.
    """
    policy = make_strategy()

    actions, state = policy({"s_nh4_5": jnp.asarray(4.0)}, PIControllerState.create())

    assert 1.5 < actions["do_setpoint"] <= 3.0
    assert actions["aerated_fraction"] == 1.0
    assert actions["carbon_flow"] == 0.0
    assert state.integral > 0.0
