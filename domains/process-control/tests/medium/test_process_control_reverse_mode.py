from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
import pytest
from process_control.integration import advance_ode


def test_reverse_mode_differentiates_a_guarded_advance_parameter() -> None:
    """Differentiate a constant rate through the guarded advance to verify the reverse-mode boundary."""
    initial = jnp.asarray((2.0,))
    duration = 1.5

    def derivative(state: jax.Array, rate: jax.Array) -> jax.Array:
        return jnp.full_like(state, rate)

    def final_state(rate: jax.Array) -> jax.Array:
        def slope(state: jax.Array) -> jax.Array:
            return derivative(state, rate)

        result = advance_ode(
            slope,
            lambda state: state,
            initial,
            duration,
            substeps=2,
        )
        return result.state[0]

    gradient = jax.grad(final_state)(jnp.asarray(0.25))

    assert float(gradient) == pytest.approx(duration, abs=1e-6)
