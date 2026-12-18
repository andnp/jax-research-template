import jax.numpy as jnp
import pytest
from process_control.disturbances.types import RAIN_STORM_FLOW_PER_MAGNITUDE, rain_storm_flow


@pytest.mark.parametrize(("flow", "magnitude"), [(50.0, 3.0), (0.0, 0.0), (12.5, 0.4)])
def test_rain_storm_raises_flow_by_its_magnitude(flow: float, magnitude: float) -> None:
    """A rain storm adds flow in proportion to its magnitude."""
    result = rain_storm_flow(jnp.asarray(flow), jnp.asarray(magnitude))

    assert result == pytest.approx(flow + magnitude * RAIN_STORM_FLOW_PER_MAGNITUDE)
