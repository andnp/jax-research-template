import jax
import jax.numpy as jnp
from process_control.controllers.pi_controller import PIControllerState
from process_control_benchmarks.bsm1_avn.avn_regmi_2014 import make_strategy


def test_avn_strategy_controls_ammonia_minus_oxidized_nitrogen() -> None:
    """
    Regmi (2014), transcribed by Sadowski (2015), §3.2.3 p. 74, targets NH₄-N − NOx-N = 0.
    """
    policy = make_strategy()
    observation = {
        "s_nh4_5": jnp.asarray(2.0),
        "s_no2_5": jnp.asarray(0.5),
        "s_no3_5": jnp.asarray(1.5),
        "s_no3_2": jnp.asarray(1.0),
    }

    actions, state = policy(observation, PIControllerState.create())

    assert actions["aerated_fraction"] == 0.65
    assert actions["do_setpoint"] == 1.5
    assert actions["carbon_flow"] == 0.0
    assert state.integral == 0.0


def test_avn_strategy_increases_fraction_for_ammonia_excess() -> None:
    """
    The §4.2.3.3 p. 85 transcription raises aeration for NH₄ excess, within its action bounds.
    """
    policy = make_strategy()
    observation = {
        "s_nh4_5": jnp.asarray(100.0),
        "s_no2_5": jnp.asarray(0.0),
        "s_no3_5": jnp.asarray(0.0),
        "s_no3_2": jnp.asarray(1.0),
    }

    actions, _ = policy(observation, PIControllerState.create())

    assert 0.65 < actions["aerated_fraction"] <= 1.0


def test_avn_setpoint_and_do_accept_traced_values() -> None:
    """
    A negative AvN setpoint raises aeration for one observation while the configured DO setpoint passes through.
    """
    observation = {
        "s_nh4_5": jnp.asarray(2.0),
        "s_no2_5": jnp.asarray(0.5),
        "s_no3_5": jnp.asarray(1.5),
        "s_no3_2": jnp.asarray(1.0),
    }

    def actions(avn_setpoint: jax.Array, do_setpoint: jax.Array) -> jax.Array:
        policy = make_strategy(avn_setpoint_mg_l=avn_setpoint, do_setpoint_mg_l=do_setpoint)
        result, _ = policy(observation, PIControllerState.create())
        return jnp.stack([result["aerated_fraction"], result["do_setpoint"]])

    avn_setpoints = jnp.asarray([0.0, -1.0])
    do_setpoints = jnp.asarray([1.2, 2.0])
    outputs = jax.jit(jax.vmap(actions))(avn_setpoints, do_setpoints)

    assert outputs[1, 0] > outputs[0, 0]
    assert jnp.allclose(outputs[:, 1], do_setpoints)
