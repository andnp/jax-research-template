import jax
import jax.numpy as jnp
from process_control.controllers.pi_controller import PIControllerState
from process_control_benchmarks.bsm1_avn.nh4_do_cascade import make_strategy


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


def test_ammonia_target_and_carbon_flow_accept_traced_values() -> None:
    """
    A higher NH₄ target lowers the same-observation DO setpoint, while carbon passes through under vmap.
    """
    observation = {"s_nh4_5": jnp.asarray(2.0)}

    def actions(target: jax.Array, carbon: jax.Array) -> jax.Array:
        policy = make_strategy(nh4_target_mg_l=target, carbon_flow=carbon)
        result, _ = policy(observation, PIControllerState.create())
        return jnp.stack([result["do_setpoint"], result["carbon_flow"]])

    targets = jnp.asarray([1.0, 2.0])
    carbon_flows = jnp.asarray([0.1, 0.2])
    outputs = jax.jit(jax.vmap(actions))(targets, carbon_flows)

    assert outputs[1, 0] < outputs[0, 0]
    assert jnp.allclose(outputs[:, 1], carbon_flows)
