import jax.numpy as jnp
from process_control.controllers.ratio import RatioParams, output


def test_ratio_control_scales_and_clips_dosing() -> None:
    """
    The dosing request is proportional to the measured quantity and respects actuator limits.
    """
    params = RatioParams(ratio=2.0, output_min=0.0, output_max=5.0)

    assert output(jnp.asarray(1.5), params) == 3.0
    assert output(jnp.asarray(4.0), params) == 5.0
