"""Tests for reusable redundant-analyzer selection."""

import jax
import jax.numpy as jnp
import pytest
from process_control.sensors.redundant import SensorSelection, select_redundant_measurement


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (SensorSelection.AVERAGE, 3.0),
        (SensorSelection.MINIMUM, 2.0),
        (SensorSelection.MAXIMUM, 4.0),
    ],
)
def test_redundant_measurement_selection_is_jittable(selection: SensorSelection, expected: float) -> None:
    """Select the configured reduction across redundant scalar sensors under JIT."""
    compiled_selector = jax.jit(select_redundant_measurement, static_argnums=(1,))

    actual = compiled_selector(jnp.array([2.0, 4.0]), selection)

    assert jnp.isclose(actual, expected)
