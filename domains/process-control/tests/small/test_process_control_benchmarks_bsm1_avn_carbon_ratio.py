import jax.numpy as jnp
from process_control.controllers.pi_controller import PIControllerState
from process_control_benchmarks.bsm1_avn.avn_regmi_2014 import (
    AVN_CARBON_RATIO_GAP_FILL,
    AVN_CARBON_THRESHOLD_MG_L,
    make_strategy,
)


def test_carbon_ratio_starts_above_the_nitrate_threshold() -> None:
    """
    The ratio carbon feed stays off at and below the 1 mg/L nitrate threshold.
    """
    policy = make_strategy(carbon=AVN_CARBON_RATIO_GAP_FILL, nitrate_threshold_mg_l=AVN_CARBON_THRESHOLD_MG_L)
    base = {"s_nh4_5": jnp.asarray(1.0), "s_no2_5": jnp.asarray(0.0), "s_no3_5": jnp.asarray(0.0)}

    at_threshold, _ = policy({**base, "s_no3_2": jnp.asarray(AVN_CARBON_THRESHOLD_MG_L)}, PIControllerState.create())
    below_threshold, _ = policy({**base, "s_no3_2": jnp.asarray(0.5)}, PIControllerState.create())

    assert at_threshold["carbon_flow"] == 0.0
    assert below_threshold["carbon_flow"] == 0.0


def test_carbon_ratio_reaches_and_respects_full_scale() -> None:
    """
    The design ratio reaches 5/24 m³/h at 5 mg/L and remains clipped above that concentration.
    """
    policy = make_strategy(carbon=AVN_CARBON_RATIO_GAP_FILL)
    base = {"s_nh4_5": jnp.asarray(1.0), "s_no2_5": jnp.asarray(0.0), "s_no3_5": jnp.asarray(0.0)}

    full_scale, _ = policy({**base, "s_no3_2": jnp.asarray(5.0)}, PIControllerState.create())
    above_scale, _ = policy({**base, "s_no3_2": jnp.asarray(9.0)}, PIControllerState.create())

    assert jnp.isclose(full_scale["carbon_flow"], 5.0 / 24.0)
    assert jnp.isclose(above_scale["carbon_flow"], 5.0 / 24.0)
