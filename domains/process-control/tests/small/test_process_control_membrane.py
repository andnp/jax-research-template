"""Focused tests for membrane Flowsheet dynamics and event timing."""

from collections.abc import Mapping
from dataclasses import replace

import jax.numpy as jnp
import pytest
from process_control.fields import Phase
from process_control.flowsheet import Flowsheet, FlowsheetReport, Node, Port, build_flowsheet
from process_control.fluids.water_viscosity import water_viscosity
from process_control.integration_records import AdvanceResult, AdvanceStatus, IntegrationContext
from process_control.streams import Stream
from process_control.units.membrane import (
    BACKWASH_ACTIVE,
    BACKWASH_INPUT,
    CIP_ACTIVE,
    FLUX_INPUT,
    SCOUR_INPUT,
    MembraneFiltration,
    MembraneParams,
    MembraneUnitState,
    initial_unit_state,
    membrane_policy,
    membrane_schema,
)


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
    flux: float = 0.03,
    scour: float = 0.0,
) -> tuple[MembraneUnitState, IntegrationContext, FlowsheetReport, AdvanceResult[Mapping[str, object]]]:
    inputs = {
        f"filter.{FLUX_INPUT}": jnp.asarray(flux),
        f"filter.{SCOUR_INPUT}": jnp.asarray(scour),
        f"filter.{BACKWASH_INPUT}": jnp.asarray(trigger),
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


def test_flowsheet_fouling_increases_with_flux_and_tracks_deposited_mass() -> None:
    """Higher flux deposits more cake, with irreversible resistance tied to that deposit."""
    params = MembraneParams()
    flowsheet, context = _bound_membrane(params)

    low_flux, _, _, low_result = _advance_membrane(
        flowsheet, initial_unit_state(), context, 0.01, 0.0, flux=0.01
    )
    high_flux, _, _, high_result = _advance_membrane(
        flowsheet, initial_unit_state(), context, 0.01, 0.0, flux=0.05
    )

    assert int(low_result.status) == AdvanceStatus.SUCCESS
    assert int(high_result.status) == AdvanceStatus.SUCCESS
    assert float(high_flux.r_reversible) > float(low_flux.r_reversible)
    assert float(high_flux.r_irreversible) > float(low_flux.r_irreversible)
    assert float(high_flux.r_irreversible) == pytest.approx(
        params.irr_fraction * float(high_flux.r_reversible), rel=1e-5
    )


def test_flowsheet_air_scour_reduces_fouling_rate() -> None:
    """Maximum scour reduces the resistance deposited over the same interval."""
    params = MembraneParams()
    flowsheet, context = _bound_membrane(params)

    unscoured, _, _, unscoured_result = _advance_membrane(
        flowsheet, initial_unit_state(), context, 0.01, 0.0
    )
    scoured, _, _, scoured_result = _advance_membrane(
        flowsheet, initial_unit_state(), context, 0.01, 0.0, scour=1.0
    )

    assert int(unscoured_result.status) == AdvanceStatus.SUCCESS
    assert int(scoured_result.status) == AdvanceStatus.SUCCESS
    assert float(scoured.r_reversible) < float(unscoured.r_reversible)


def test_flowsheet_tmp_obeys_resistance_in_series_law() -> None:
    """Reported operating TMP follows flux times viscosity times total resistance."""
    params = MembraneParams(alpha_cake=0.0)
    flowsheet, context = _bound_membrane(params)
    initial = replace(
        initial_unit_state(), r_reversible=jnp.asarray(2e12), r_irreversible=jnp.asarray(3e12)
    )

    state, _, report, result = _advance_membrane(flowsheet, initial, context, 0.01, 0.0)
    tmp = report.diagnostics[("filter", "tmp_pa")]
    expected = (
        jnp.asarray(0.03 / 3600.0)
        * water_viscosity(params.water_temp_c)
        * (params.r_membrane + state.r_reversible + state.r_irreversible)
    )

    assert int(result.status) == AdvanceStatus.SUCCESS
    assert jnp.allclose(tmp, expected, rtol=1e-6)


def test_flowsheet_membrane_balances_feed_flow_and_solids() -> None:
    """Check the complete filtration stream balance.

    Total feed flow and TSS leave through permeate and retentate.
    """
    params = MembraneParams()
    flowsheet, context = _bound_membrane(params)
    _, _, report, result = _advance_membrane(flowsheet, initial_unit_state(), context, 0.01, 0.0)

    assert int(result.status) == AdvanceStatus.SUCCESS
    permeate = report.outlets["permeate"]
    retentate = report.outlets["retentate"]
    assert float(permeate.flow + retentate.flow) == pytest.approx(10.0)
    assert float(permeate.flow * permeate.components[0] + retentate.flow * retentate.components[0]) == pytest.approx(
        500.0
    )
    assert float(permeate.components[0]) == pytest.approx(0.05, abs=1e-6)


def test_membrane_exposes_pumping_power_using_live_efficiency() -> None:
    """The stage diagnostic uses current hydraulic efficiency and permeate flow."""
    params = MembraneParams(alpha_cake=0.0)
    flowsheet, context = _bound_membrane(params)

    _, _, report, result = _advance_membrane(flowsheet, initial_unit_state(), context, 0.01, 0.0)
    permeate_flow = report.outlets["permeate"].flow
    tmp = report.diagnostics[("filter", "tmp_pa")]

    assert int(result.status) == AdvanceStatus.SUCCESS
    assert float(report.diagnostics[("filter", "pumping_power_kw")]) == pytest.approx(
        float(tmp * permeate_flow) / (3.6e6 * params.pump_efficiency), rel=2e-6
    )


def test_backwash_event_resets_its_clock_for_repeated_washes() -> None:
    """A wash starts and completes with a cycle-local clock, then can run again."""
    params = MembraneParams(bw_duration=0.02, bw_recovery=0.75, alpha_cake=0.0, cip_interval=1e6)
    flowsheet, context = _bound_membrane(params)
    state = replace(initial_unit_state(), r_reversible=jnp.asarray(100.0))

    state, context, _, first = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 1
    assert int(first.status) == AdvanceStatus.SUCCESS

    state, context, report, second = _advance_membrane(flowsheet, state, context, 0.011, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 0, (
        f"time={float(state.backwash_time)}, status={int(second.status)}, context={context.modes}, "
        f"check={second.checks}"
    )
    assert float(state.backwash_time) == pytest.approx(0.0, abs=2e-6)
    assert float(state.r_reversible) == pytest.approx(25.0, rel=3e-5)
    assert float(report.outlets["permeate"].flow) == pytest.approx(3.0)
    assert float(report.diagnostics[("filter", "tmp_pa")]) == pytest.approx(
        float(
            jnp.asarray(0.03 / 3600.0)
            * water_viscosity(params.water_temp_c)
            * (params.r_membrane + state.r_reversible + state.r_irreversible)
        ),
        rel=1e-6,
    )
    assert int(second.status) == AdvanceStatus.SUCCESS

    state, context, _, _ = _advance_membrane(flowsheet, state, context, 0.01, 0.0)
    state, context, _, third = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 1
    assert float(state.backwash_time) == pytest.approx(0.01, abs=2e-6)
    assert float(state.r_reversible) == pytest.approx(12.5, rel=3e-5)
    assert int(third.status) == AdvanceStatus.SUCCESS


def test_backwash_completion_resets_clock_at_step_boundary() -> None:
    """A wash ending at the interval boundary leaves its cycle clock rebased."""
    params = MembraneParams(bw_duration=0.02, alpha_cake=0.0, cip_interval=1e6)
    flowsheet, context = _bound_membrane(params)
    state = replace(initial_unit_state(), r_reversible=jnp.asarray(100.0))

    state, context, _, started = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 1
    assert int(started.status) == AdvanceStatus.SUCCESS

    state, context, _, boundary = _advance_membrane(flowsheet, state, context, 0.01, 1.0)
    assert int(boundary.status) == AdvanceStatus.SUCCESS

    state, context, _, completed = _advance_membrane(flowsheet, state, context, 0.001, 1.0)
    assert int(context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 0
    assert float(state.backwash_time) == pytest.approx(0.0, abs=2e-6)
    assert int(completed.status) == AdvanceStatus.SUCCESS


def test_flowsheet_backwash_is_timestep_invariant() -> None:
    """A timed wash yields the same recovery and production across coarse or fine steps."""
    params = MembraneParams(bw_duration=0.03, bw_recovery=0.75, alpha_cake=0.0, cip_interval=1e6)
    flowsheet, context = _bound_membrane(params)
    initial = replace(initial_unit_state(), r_reversible=jnp.asarray(100.0))

    coarse, coarse_context, _, coarse_result = _advance_membrane(flowsheet, initial, context, 0.05, 1.0)

    fine = initial
    fine_context = context
    fine_result = None
    for index in range(5):
        fine, fine_context, _, fine_result = _advance_membrane(
            flowsheet, fine, fine_context, 0.01, float(index == 0)
        )

    assert int(coarse_result.status) == AdvanceStatus.SUCCESS
    assert fine_result is not None
    assert int(fine_result.status) == AdvanceStatus.SUCCESS
    assert int(coarse_context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 0
    assert int(fine_context.modes[f"filter.{BACKWASH_ACTIVE}"]) == 0
    assert float(coarse.r_reversible) == pytest.approx(float(fine.r_reversible), rel=1e-5)
    assert float(coarse.backwash_time) == pytest.approx(float(fine.backwash_time), abs=2e-6)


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
    assert float(report.outlets["permeate"].flow) == 0.0
    assert int(first.status) == AdvanceStatus.SUCCESS

    state, context, _, second = _advance_membrane(flowsheet, state, context, 0.011, 0.0)
    assert int(context.modes[f"filter.{CIP_ACTIVE}"]) == 0, (
        f"time={float(state.cip_time)}, status={int(second.status)}, context={context.modes}, "
        f"check={second.checks}"
    )
    assert float(state.r_reversible) == pytest.approx(1e9, rel=1e-4)
    assert float(state.r_irreversible) == pytest.approx(2e11, rel=3e-5)
    assert float(state.cip_time) == pytest.approx(0.0, abs=2e-6)
    assert int(second.status) == AdvanceStatus.SUCCESS
