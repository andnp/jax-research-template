import jax.numpy as jnp
import pytest
from process_control.controllers.pi_controller import PIControllerParams, PIControllerState, step_with_diagnostics
from process_control_benchmarks.bsm1.controller_tuning import BSM1_NITRATE_CONTROLLER, BSM1_OXYGEN_CONTROLLER


@pytest.mark.parametrize(
    ("params", "offset", "maximum"),
    [(BSM1_OXYGEN_CONTROLLER, 144.0 / 24.0, 360.0 / 24.0), (BSM1_NITRATE_CONTROLLER, 18500.0 / 24.0, 92230.0 / 24.0)],
)
def test_reference_controller_presets_match_per_hour_offsets_and_limits(
    params: PIControllerParams, offset: float, maximum: float
) -> None:
    """BSM1 tunings output the reference offset at zero error within hourly actuator limits.

    Each preset retains its reference offset and hourly actuator ceiling.
    """
    _, result = step_with_diagnostics(PIControllerState.create(), jnp.array(1.0), jnp.array(1.0), params, jnp.array(0.01))

    assert float(result.saturated) == pytest.approx(offset)
    assert params.output_max == pytest.approx(maximum)
