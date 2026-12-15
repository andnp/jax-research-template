"""Focused tests for membrane backwash timing."""

from collections.abc import Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.fields import Phase
from process_control.flowsheet import Flowsheet, FlowsheetReport, Node, Port, build_flowsheet
from process_control.integration_records import AdvanceResult, AdvanceStatus, IntegrationContext
from process_control.streams import Stream
from process_control.units.membrane import (
    BACKWASH_ACTIVE,
    BACKWASH_COUNT,
    BACKWASH_INPUT,
    CIP_ACTIVE,
    CIP_COUNT,
    FLUX_INPUT,
    SCOUR_INPUT,
    MembraneFiltration,
    MembraneParams,
    MembraneState,
    MembraneUnitState,
    compute_tmp,
    initial_unit_state,
    membrane_policy,
    membrane_schema,
    relative_permeability,
)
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


def _bound_membrane(params: MembraneParams) -> tuple[Flowsheet, IntegrationContext]:
    unit = MembraneFiltration(membrane_schema())
    flowsheet = build_flowsheet(
        {"filter": Node(unit, params, policy=membrane_policy(unit))},
        [],
        {"feed": Port("filter", "feed")},
        {"permeate": Port("filter", "permeate"), "retentate": Port("filter", "retentate")},
    )
    modes = {f"filter.{name}": 0 for name in unit.mode_ports}
    return flowsheet, flowsheet.initial_context(modes)


def _feed() -> Stream:
    schema = membrane_schema()
    return Stream(
        flow=jnp.asarray(10.0),
        components=jnp.asarray([50.0]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )


def _advance_membrane(
    flowsheet: Flowsheet,
    state: MembraneUnitState,
    context: IntegrationContext,
    dt: float,
    trigger: float,
) -> tuple[MembraneUnitState, IntegrationContext, FlowsheetReport, AdvanceResult[Mapping[str, object]]]:
    inputs = {
        FLUX_INPUT: jnp.asarray(0.03),
        SCOUR_INPUT: jnp.asarray(0.0),
        BACKWASH_INPUT: jnp.asarray(trigger),
    }
    inlets = {"feed": _feed()}
    result = flowsheet.advance(
        {"filter": state}, inlets, inputs, dt, 16, context, integrator="rk4"
    )
    filter_state = result.state["filter"]
    if not isinstance(filter_state, MembraneUnitState):
        raise TypeError("membrane advance returned an unexpected filter state")
    report = flowsheet.report(result.state, inlets, inputs | result.context.modes)
    return filter_state, result.context, report, result


def test_flowsheet_membrane_balances_feed_flow_and_solids() -> None:
    """Check the complete filtration stream balance.

    Total feed flow and TSS leave through permeate and retentate.
    """
    params = MembraneParams()
    flowsheet, context = _bound_membrane(params)
    state, _, report, result = _advance_membrane(flowsheet, initial_unit_state(), context, 0.01, 0.0)
    del state

    assert int(result.status) == AdvanceStatus.SUCCESS
    permeate = report.outlets["permeate"]
    retentate = report.outlets["retentate"]
    assert float(permeate.flow + retentate.flow) == pytest.approx(10.0)
    assert float(permeate.flow * permeate.components[0] + retentate.flow * retentate.components[0]) == pytest.approx(
        500.0
    )
    assert float(permeate.components[0]) == pytest.approx(0.05, abs=1e-6)


def test_flowsheet_accumulates_permeate_volume_and_pumping_energy() -> None:
    """Check unit accumulators integrate production and hydraulic work.

    Constant clean-state TMP makes the interval energy integral exact.
    """
    params = MembraneParams(alpha_cake=0.0)
    flowsheet, context = _bound_membrane(params)

    state, _, report, result = _advance_membrane(flowsheet, initial_unit_state(), context, 0.01, 0.0)
    permeate_flow = report.outlets["permeate"].flow
    tmp = report.diagnostics[("filter", "tmp_pa")]

    assert int(result.status) == AdvanceStatus.SUCCESS
    assert float(state.permeate_volume) == pytest.approx(float(permeate_flow) * 0.01)
    assert float(state.pumping_energy_kwh) == pytest.approx(
        float(tmp * permeate_flow) * 0.01 / (3.6e6 * params.pump_efficiency), rel=2e-6
    )


def test_backwash_event_restarts_from_cumulative_time_for_a_second_wash() -> None:
    """Check repeated timer completion without resetting cumulative state.

    A second backwash uses the next integer-count duration threshold.
    """
    params = MembraneParams(bw_duration=0.02, bw_recovery=0.75, alpha_cake=0.0, cip_interval=1e6)
    flowsheet, context = _bound_membrane(params)
    state = replace(initial_unit_state(), r_reversible=jnp.asarray(100.0))

    state, context, _, first = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 1
    assert int(context.modes[f"filter.{BACKWASH_COUNT}"]) == 1
    assert int(first.status) == AdvanceStatus.SUCCESS
    assert float(state.permeate_volume) == pytest.approx(0.0)
    assert float(state.pumping_energy_kwh) == pytest.approx(0.0)

    state, context, _, second = _advance_membrane(flowsheet, state, context, 0.011, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 0, (
        f"time={float(state.backwash_time)}, status={int(second.status)}, context={context.modes}, "
        f"check={second.checks}"
    )
    assert float(state.r_reversible) == pytest.approx(25.0, rel=3e-5)
    assert int(second.status) == AdvanceStatus.SUCCESS

    state, context, _, _ = _advance_membrane(flowsheet, state, context, 0.01, 0.0)
    state, context, _, third = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 1
    assert int(context.modes[f"filter.{BACKWASH_COUNT}"]) == 2
    assert float(state.r_reversible) == pytest.approx(12.5, rel=3e-5)
    assert int(third.status) == AdvanceStatus.SUCCESS


def test_forced_cip_uses_event_duration_and_continuous_recovery_rates() -> None:
    """Check the TMP trip and full-duration CIP recovery.

    Reversible and irreversible resistance approach their configured targets continuously.
    """
    params = MembraneParams(
        alpha_cake=0.0,
        max_tmp=13_000.0,
        forced_cip_duration=0.02,
        cip_recovery=0.8,
        cip_reversible_recovery=0.999,
    )
    flowsheet, context = _bound_membrane(params)
    state = replace(initial_unit_state(), r_reversible=jnp.asarray(1e12), r_irreversible=jnp.asarray(1e12))

    state, context, report, first = _advance_membrane(flowsheet, state, context, 0.01, 0.0)
    assert int(context.modes[f"filter.{CIP_ACTIVE}"]) == 1
    assert int(context.modes[f"filter.{CIP_COUNT}"]) == 1
    assert float(report.outlets["permeate"].flow) == 0.0
    assert int(first.status) == AdvanceStatus.SUCCESS

    state, context, _, second = _advance_membrane(flowsheet, state, context, 0.011, 0.0)
    assert int(context.modes[f"filter.{CIP_ACTIVE}"]) == 0, (
        f"time={float(state.cip_time)}, status={int(second.status)}, context={context.modes}, "
        f"check={second.checks}"
    )
    assert float(state.r_reversible) == pytest.approx(1e9, rel=1e-4)
    assert float(state.r_irreversible) == pytest.approx(2e11, rel=3e-5)
    assert int(second.status) == AdvanceStatus.SUCCESS
