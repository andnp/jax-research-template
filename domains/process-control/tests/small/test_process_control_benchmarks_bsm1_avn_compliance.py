from collections.abc import Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.bsm1_avn.compliance import advance, reset


@pytest.fixture
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def test_compliance_uses_quadrature_masses_for_rolling_and_composite(float64: None) -> None:
    """Integrated masses and flow produce the expected rolling and two-hour means.

    The compliance path derives concentrations from quadrature totals.
    """
    del float64
    state = reset(window_steps=2)
    state = advance(
        state, jnp.asarray(2.0), jnp.asarray(20.0), jnp.asarray(30.0), jnp.asarray(15.0),
        jnp.asarray(2024), jnp.asarray(0.8), jnp.asarray(0.1), jnp.asarray(1.0), 2.0,
    )
    assert jnp.allclose(state.rolling_nh4, 10.0)
    assert state.composite_count == 0
    state = advance(
        state, jnp.asarray(2.0), jnp.asarray(40.0), jnp.asarray(50.0), jnp.asarray(15.0),
        jnp.asarray(2024), jnp.asarray(0.7), jnp.asarray(0.2), jnp.asarray(1.0), 2.0,
    )
    assert jnp.allclose(state.rolling_nh4, 15.0)
    assert jnp.allclose(state.last_composite_nh4, 15.0)
    assert jnp.allclose(state.last_composite_nges, 20.0)
    assert state.composite_count == 1


def test_compliance_resets_annual_levy_counters_at_calendar_year(float64: None) -> None:
    """A new calendar year clears annual violations while cumulative counts remain.

    Lifetime compliance totals persist across the levy assessment boundary.
    """
    del float64
    state = reset(window_steps=1)
    state = advance(
        state, jnp.asarray(1.0), jnp.asarray(20.0), jnp.asarray(30.0), jnp.asarray(12.0),
        jnp.asarray(2024), jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), 1.0,
    )
    state = advance(
        state, jnp.asarray(1.0), jnp.asarray(20.0), jnp.asarray(30.0), jnp.asarray(12.0),
        jnp.asarray(2025), jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(1.0), 1.0,
    )
    assert state.nh4_violation_count == 2
    assert state.nges_violation_count == 2
    assert state.composite_count == 2
    assert state.assessed_composite_count == 2
    assert state.annual_nges_violation_count == 1
    assert state.annual_maximum_nges_exceedance_percent > 0.0
    assert state.levy_assessment_year == 2025
