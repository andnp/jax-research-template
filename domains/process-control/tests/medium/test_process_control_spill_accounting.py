"""Check accepted spill and component transfers across a mid-interval crest crossing."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.balance import check_conservation
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import Phase, PrescribedContext
from process_control.flowsheet import Flowsheet, Node, Port, build_flowsheet
from process_control.integration_records import AdvanceResult, AdvanceStatus
from process_control.inventory import HoldupState
from process_control.streams import Stream
from process_control.units.holdup import HoldupParams, OverflowLaw, VariableHoldup, holdup_policy

SCHEMA = ComponentSchema(
    names=("tracer",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("kg/m3", Quantity.PROXY, "tracer"),),
)
CONTEXT = PrescribedContext(pressure_pa=101325.0)


def _plant() -> Flowsheet:
    unit = VariableHoldup(
        SCHEMA,
        inlets=("feed",),
        draws=("outlet",),
        overflow="spill",
        overflow_law=OverflowLaw.CAPACITY,
        context=CONTEXT,
    )
    return build_flowsheet(
        {"tank": Node(unit, HoldupParams(v_min_m3=0.1, capacity_m3=12.0), policy=holdup_policy(unit))},
        connections=(),
        inlets={"feed": Port("tank", "feed")},
        outlets={"outlet": Port("tank", "outlet"), "spill": Port("tank", "spill")},
        ledgers=(
            liquid_transfer_ledger("spill", Port("tank", "spill"), SCHEMA),
            liquid_transfer_ledger("outlet", Port("tank", "outlet"), SCHEMA),
        ),
    )


def _feed(flow: jax.Array) -> Stream:
    return Stream(flow, jnp.asarray([2.0]), jnp.asarray(293.15), jnp.asarray(101325.0), SCHEMA, Phase.LIQUID)


def _advance(flow: jax.Array) -> AdvanceResult[Mapping[str, object]]:
    plant = _plant()
    state: Mapping[str, object] = {"tank": HoldupState(jnp.asarray(11.8), jnp.asarray([23.6]))}
    return plant.advance(
        state,
        {"feed": _feed(flow)},
        {"tank.temperature_k": jnp.asarray(293.15), "tank.q_outlet": jnp.asarray(48.0)},
        jnp.asarray(1.0 / 60.0),
        16,
        plant.initial_context({"tank.capacity_active": 0, "tank.draw_interlock": 0}),
    )


def _tank(result: AdvanceResult[Mapping[str, object]]) -> HoldupState:
    tank = result.state["tank"]
    assert isinstance(tank, HoldupState)
    return tank


def test_mid_interval_spill_uses_accepted_integral() -> None:
    """A 0.5 m³/min net inflow crosses 12 m³ at 0.4 min and spills 0.3 m³."""
    result = jax.jit(_advance)(jnp.asarray(78.0))

    assert int(result.status) == AdvanceStatus.SUCCESS
    tank = _tank(result)
    assert float(tank.volume_m3) == pytest.approx(12.0, abs=1e-7)
    spill = result.quadratures["spill"]
    assert float(spill["volume"]) == pytest.approx(0.3, abs=2e-5)
    assert float(spill["tracer"]) == pytest.approx(0.6, abs=2e-5)
    volume_check = check_conservation(
        jnp.asarray([11.8, tank.volume_m3]),
        {"feed": jnp.asarray([1.3]), "outlet": jnp.asarray([-0.8]), "spill": -spill["volume"][None]},
        valid=jnp.asarray([True]),
        atol=2e-5,
    )
    assert bool(volume_check.passed[0])
    omitted = check_conservation(
        jnp.asarray([11.8, tank.volume_m3]),
        {"net": jnp.asarray([0.5])},
        valid=jnp.asarray([True]),
        atol=2e-5,
    )
    assert not bool(omitted.passed[0])
    endpoint_check = check_conservation(
        jnp.asarray([11.8, tank.volume_m3]),
        {"feed": jnp.asarray([1.3]), "outlet": jnp.asarray([-0.8]), "spill": jnp.asarray([-0.5])},
        valid=jnp.asarray([True]),
        atol=2e-5,
    )
    assert not bool(endpoint_check.passed[0])
    tracer_check = check_conservation(
        jnp.asarray([23.6, tank.amount_coordinates[0]]),
        {
            "feed": jnp.asarray([2.6]),
            "outlet": -result.quadratures["outlet"]["tracer"][None],
            "spill": -spill["tracer"][None],
        },
        valid=jnp.asarray([True]),
        atol=2e-5,
    )
    assert bool(tracer_check.passed[0])
