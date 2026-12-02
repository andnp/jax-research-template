"""Focused tests for membrane backwash timing."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.units.membrane import MembraneParams, MembraneState, compute_tmp, relative_permeability
from process_control.units.membrane import reset as membrane_reset
from process_control.units.membrane import step as membrane_step


def _cleaning_params() -> MembraneParams:
    return MembraneParams(
        bw_duration=0.03,
        bw_recovery=0.75,
        alpha_cake=0.0,
        cip_interval=1e6,
    )


def _step(state: MembraneState, params: MembraneParams, dt: float, trigger: float):
    return membrane_step(
        state,
        jnp.array(50.0),
        jnp.array(0.03),
        jnp.array(0.0),
        jnp.array(trigger),
        params,
        jnp.array(dt),
    )


def test_backwash_uses_duration_and_ignores_held_trigger() -> None:
    params = _cleaning_params()
    state = replace(
        membrane_reset(params, jax.random.PRNGKey(0)),
        r_reversible=jnp.array(100.0),
    )

    for _ in range(3):
        state, _, _, flow, _, _ = _step(state, params, 0.01, 1.0)
        assert float(flow) == pytest.approx(0.0)

    assert not bool(state.is_backwashing)
    assert float(state.backwash_remaining) == pytest.approx(0.0)
    assert float(state.r_reversible) == pytest.approx(25.0, rel=1e-6)
    state, _, _, flow, _, _ = _step(state, params, 0.01, 1.0)
    assert float(flow) == pytest.approx(3.0)
    assert float(state.r_reversible) == pytest.approx(25.0, rel=1e-6)


def test_relative_permeability_decreases_with_fouling() -> None:
    """The clean-to-current resistance ratio falls as reversible and irreversible fouling accumulate."""
    params = MembraneParams()
    clean = membrane_reset(params, jax.random.PRNGKey(4))
    fouled = replace(clean, r_reversible=jnp.array(2e12), r_irreversible=jnp.array(3e12))

    clean_ratio = relative_permeability(clean, params)
    fouled_ratio = relative_permeability(fouled, params)

    assert jnp.allclose(clean_ratio, params.r_membrane / (params.r_membrane + 1e-10))
    assert jnp.allclose(fouled_ratio, 1.0 / 6.0)
    assert float(fouled_ratio) < float(clean_ratio)


def test_backwash_is_timestep_invariant() -> None:
    params = _cleaning_params()
    initial = replace(
        membrane_reset(params, jax.random.PRNGKey(1)),
        r_reversible=jnp.array(100.0),
    )

    coarse, _, _, _, _, _ = _step(initial, params, 0.05, 1.0)

    fine = initial
    for index in range(5):
        fine, _, _, _, _, _ = _step(fine, params, 0.01, float(index == 0))

    assert float(coarse.r_reversible) == pytest.approx(float(fine.r_reversible), rel=1e-6)
    assert float(coarse.permeate_volume) == pytest.approx(float(fine.permeate_volume), rel=1e-6)
    assert float(coarse.hours_since_bw) == pytest.approx(float(fine.hours_since_bw), rel=1e-6)
    assert float(coarse.backwash_remaining) == pytest.approx(0.0)
    assert not bool(coarse.is_backwashing)


def test_backwash_retrigger_requires_command_release() -> None:
    params = replace(_cleaning_params(), bw_duration=0.01)
    state = replace(
        membrane_reset(params, jax.random.PRNGKey(2)),
        r_reversible=jnp.array(100.0),
    )

    state, _, _, _, _, _ = _step(state, params, 0.01, 1.0)
    state, _, _, _, _, _ = _step(state, params, 0.01, 1.0)
    assert float(state.r_reversible) == pytest.approx(25.0, rel=1e-6)

    state, _, _, _, _, _ = _step(state, params, 0.01, 0.0)
    state, _, _, _, _, _ = _step(state, params, 0.01, 1.0)
    assert float(state.r_reversible) == pytest.approx(6.25, rel=1e-6)


def test_step_reports_only_the_rising_edge_of_backwash() -> None:
    """Report a backwash start once, suppress held commands, and rearm after release."""
    params = _cleaning_params()
    state = membrane_reset(params, jax.random.PRNGKey(7))

    state, _, _, _, started, _ = _step(state, params, 0.01, 1.0)
    state, _, _, _, held, _ = _step(state, params, 0.01, 1.0)
    state, _, _, _, released, _ = _step(state, params, 0.01, 0.0)
    _, _, _, _, restarted, _ = _step(state, params, 0.01, 1.0)

    assert bool(started)
    assert not bool(held)
    assert not bool(released)
    assert bool(restarted)


def test_pressure_triggered_cip_is_enabled_by_unit_parameters() -> None:
    """Trigger CIP from operating pressure only when the unit is configured for it."""
    params = replace(_cleaning_params(), max_tmp=1.0, forced_cip_duration=0.5)
    state = replace(
        membrane_reset(params, jax.random.PRNGKey(8)),
        r_irreversible=jnp.array(1e12),
    )

    new_state, tmp, _, _, _, cip_started = _step(state, params, 0.01, 0.0)

    assert float(tmp) >= params.max_tmp
    assert bool(cip_started)
    assert float(new_state.forced_cip_remaining) == pytest.approx(0.5)
    assert float(new_state.r_irreversible) < 1e12


def test_step_tmp_matches_public_tmp_calculation() -> None:
    """Both membrane entry points report Darcy pressure for the same resistance state."""
    params = replace(_cleaning_params(), alpha_cake=0.0)
    state = membrane_reset(params, jax.random.PRNGKey(9))

    new_state, tmp, _, _, _, _ = _step(state, params, 0.01, 0.0)
    expected = compute_tmp(jnp.array(0.03 / 3600.0), new_state, params)

    assert jnp.allclose(tmp, expected)


def _foul(flux: float, params: MembraneParams, steps: int = 300) -> MembraneState:
    state = membrane_reset(params, jax.random.PRNGKey(3))
    for _ in range(steps):
        state, _, _, _, _, _ = membrane_step(
            state, jnp.array(50.0), jnp.array(flux), jnp.array(0.0), jnp.array(0.0), params, jnp.array(0.01)
        )
    return state


def test_higher_flux_fouls_faster_for_same_feed() -> None:
    """Fouling must depend on flux, not just feed load and time: the same
    feed TSS over the same duration should deposit more cake at higher flux."""
    params = MembraneParams(cip_interval=1e6)

    low_flux_state = _foul(0.01, params)
    high_flux_state = _foul(0.05, params)

    assert float(high_flux_state.r_reversible) > float(low_flux_state.r_reversible)
    assert float(high_flux_state.r_irreversible) > float(low_flux_state.r_irreversible)


def test_irreversible_fouling_scales_with_deposited_mass() -> None:
    """Irreversible fouling should track the reversible deposit it derives
    from, not accumulate independently of it."""
    params = MembraneParams(cip_interval=1e6)

    state = _foul(0.05, params)

    assert float(state.r_irreversible) == pytest.approx(
        params.irr_fraction * float(state.r_reversible), rel=1e-4
    )


def test_partial_wash_step_reports_operating_tmp() -> None:
    """The step that ends a wash reports the pressure while permeating, not a wash-diluted average."""
    params = _cleaning_params()
    state = replace(
        membrane_reset(params, jax.random.PRNGKey(3)),
        r_reversible=jnp.array(1e13),
    )

    state, tmp_full_wash, _, _, _, _ = _step(state, params, 0.02, 1.0)
    state, tmp_partial, _, flow, _, _ = _step(state, params, 0.02, 1.0)

    assert float(tmp_full_wash) == pytest.approx(0.0)
    assert float(flow) == pytest.approx(0.03 * params.area / 2.0)
    assert float(tmp_partial) == pytest.approx(float(compute_tmp(jnp.array(0.03 / 3600.0), state, params)), rel=1e-6)
