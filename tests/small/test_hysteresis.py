"""Tests for the generic two-threshold hysteresis selector."""

import jax.numpy as jnp
import pytest
from process_control.controllers.hysteresis import hysteresis_state


def test_hysteresis_switches_at_each_boundary_and_holds_between() -> None:
    """Switch to the low state at the lower bound and the high state at the upper bound."""
    assert bool(hysteresis_state(jnp.array(True), jnp.array(600.0), 600.0, 695.0)) is False
    assert bool(hysteresis_state(jnp.array(False), jnp.array(695.0), 600.0, 695.0)) is True
    assert bool(hysteresis_state(jnp.array(True), jnp.array(650.0), 600.0, 695.0)) is True
    assert bool(hysteresis_state(jnp.array(False), jnp.array(650.0), 600.0, 695.0)) is False


def test_hysteresis_supports_reversed_state_polarity() -> None:
    """Allow the selected low and high states to represent either Boolean polarity."""
    assert bool(
        hysteresis_state(
            jnp.array(False),
            jnp.array(600.0),
            600.0,
            695.0,
            low_state=True,
            high_state=False,
        )
    )


def test_hysteresis_rejects_invalid_thresholds_or_identical_states() -> None:
    """Reject a zero-width band and indistinguishable boundary states."""
    with pytest.raises(ValueError, match="finite and increasing"):
        hysteresis_state(jnp.array(False), jnp.array(0.0), 1.0, 1.0)
    with pytest.raises(ValueError, match="boundary states must differ"):
        hysteresis_state(jnp.array(False), jnp.array(0.0), 1.0, 2.0, low_state=False, high_state=False)
