import math

import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import LocalField, Phase, PrescribedContext, StreamField
from process_control.flowsheet import Node, Port, build_flowsheet
from process_control.inventory import HoldupState, IdentityChart
from process_control.streams import Stream
from process_control.units.holdup import (
    DRAW_INTERLOCK,
    HoldupParams,
    OrificeDraw,
    OrificeDrawParams,
    ThrottledDraw,
    ThrottledDrawParams,
    VariableHoldup,
    holdup_policy,
)
from process_control.units.hydraulics import GRAVITY_M_PER_S2, PrismaticGeometry


@pytest.fixture(scope="module", autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


def _tank(area_m2: float = 2.0, initial_volume_m3: float = 8.0):
    schema = ComponentSchema(
        names=("tracer",),
        particulate=(False,),
        tss_factor=(0.0,),
        bases=(ComponentBasis("kg/m3", Quantity.PROXY, "tracer"),),
    )
    unit = VariableHoldup(
        schema,
        inlets=("feed",),
        draws=("drain",),
        chart=IdentityChart(),
        context=PrescribedContext(pressure_pa=101_325.0),
        draw_laws={"drain": OrificeDraw()},
    )
    params = HoldupParams(
        v_min_m3=jnp.asarray(0.0),
        geometry=PrismaticGeometry(jnp.asarray(area_m2)),
        draw_law_params={"drain": OrificeDrawParams(jnp.asarray(0.6), jnp.asarray(0.03))},
    )
    plant = build_flowsheet(
        {"tank": Node(unit, params, policy=holdup_policy(unit))},
        [],
        {"feed": Port("tank", "feed")},
        {"drain": Port("tank", "drain")},
    )
    state = {"tank": HoldupState(jnp.asarray(initial_volume_m3), jnp.zeros((1,)))}
    inflow = Stream(
        flow=jnp.asarray(0.0),
        components=jnp.asarray((0.0,)),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    inputs = {"tank.temperature_k": jnp.asarray(293.15)}
    context = plant.initial_context({"tank.draw_interlock": 0})
    return plant, unit, params, state, {"feed": inflow}, inputs, context


def test_head_driven_draw_tracks_torricelli_solution_with_rk4_order() -> None:
    """Stage-evaluated orifice discharge follows the analytic draining-tank solution."""
    plant, _, _, state, inlets, inputs, context = _tank()
    area_m2 = 2.0
    cd = 0.6
    diameter_m = 0.03
    orifice_area_m2 = math.pi * diameter_m**2 / 4.0
    k_per_h = 3600.0 * cd * orifice_area_m2 * math.sqrt(2.0 * GRAVITY_M_PER_S2) / (2.0 * area_m2)
    duration_h = 0.25
    initial_head_m = state["tank"].volume_m3 / area_m2
    expected_head_m = (jnp.sqrt(initial_head_m) - k_per_h * duration_h) ** 2

    errors = []
    for substeps in (1, 2, 4):
        result = plant.advance(state, inlets, inputs, duration_h, substeps, context, integrator="rk4")
        final_state = result.state["tank"]
        if not isinstance(final_state, HoldupState):
            raise TypeError("flowsheet returned a non-holdup state")
        actual_head_m = final_state.volume_m3 / area_m2
        errors.append(jnp.abs(actual_head_m - expected_head_m))

    assert errors[0] / errors[1] > 10.0
    assert errors[1] / errors[2] > 10.0


def test_head_driven_draw_is_zero_at_dry_level() -> None:
    """The head-driven outlet law receives zero head at the holdup minimum."""
    _, unit, params, state, _, _, _ = _tank(initial_volume_m3=0.0)

    def outlet_flow(volume_m3: jax.Array) -> jax.Array:
        evaluated = unit.evaluate_group(
            "draw_flows",
            HoldupState(volume_m3, state["tank"].amount_coordinates),
            {LocalField("feed", StreamField.FLOW): jnp.asarray(0.0)},
            {DRAW_INTERLOCK: jnp.asarray(0)},
            params,
        )
        return evaluated.values[0]

    flow, derivative = jax.value_and_grad(outlet_flow)(jnp.asarray(0.0))

    assert flow == 0.0
    assert derivative == 0.0


def test_head_driven_draw_is_stable_under_jit_and_vmap() -> None:
    """Batched stage evaluation preserves tank shapes and finite results under JIT."""
    plant, _, _, state, inlets, inputs, context = _tank()

    def advance(volume_m3: jax.Array) -> jax.Array:
        initial = {"tank": HoldupState(volume_m3, state["tank"].amount_coordinates)}
        result = plant.advance(initial, inlets, inputs, 0.2, 2, context, integrator="rk4")
        final_state = result.state["tank"]
        if not isinstance(final_state, HoldupState):
            raise TypeError("flowsheet returned a non-holdup state")
        return final_state.volume_m3

    volumes = jnp.asarray((4.0, 8.0, 12.0))
    actual = jax.jit(jax.vmap(advance))(volumes)

    assert actual.shape == volumes.shape
    assert jnp.all(jnp.isfinite(actual))
    assert jnp.all(actual < volumes)


def _recycle_vessel():
    schema = ComponentSchema(("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.PROXY, "tracer"),))
    unit = VariableHoldup(
        schema,
        inlets=("feed",),
        draws=("product", "recycle"),
        held_draw_laws={"recycle": ThrottledDraw()},
        context=PrescribedContext(pressure_pa=101_325.0),
    )
    params = HoldupParams(
        v_min_m3=jnp.asarray(0.0),
        geometry=PrismaticGeometry(jnp.asarray(2.0)),
        draw_law_params={"recycle": ThrottledDrawParams(jnp.asarray(0.6), 0.5 / 60.0, 4.0)},
    )
    plant = build_flowsheet(
        {"vessel": Node(unit, params, policy=holdup_policy(unit), step_sampler=unit, sampled_inputs=tuple(unit.held_outlets.values()))},
        [],
        {"feed": Port("vessel", "feed")},
        {"product": Port("vessel", "product"), "recycle": Port("vessel", "recycle")},
    )
    feed = Stream(
        flow=jnp.asarray(48.0),
        components=jnp.asarray((0.0,)),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )
    inputs = {"vessel.q_product": jnp.asarray(24.0), "vessel.u_recycle": jnp.asarray(1.0), "vessel.temperature_k": jnp.asarray(293.15)}
    return unit, plant, {"feed": feed}, inputs, plant.initial_context({"vessel.draw_interlock": 0})


def test_held_draw_is_sampled_at_the_boundary_and_held_through_the_interval() -> None:
    """At 8 m3 and unit command the throttle passes 0.6 of its 0.5 m3/min rating for the whole minute, however the volume moves."""
    unit, plant, inlets, inputs, context = _recycle_vessel()
    state = {"vessel": HoldupState(jnp.asarray(8.0), jnp.asarray((2.0,)))}

    result = plant.advance(state, inlets, inputs, 1.0 / 60.0, 4, context, integrator="rk4")
    final_state = result.state["vessel"]
    if not isinstance(final_state, HoldupState):
        raise TypeError("flowsheet returned a non-holdup state")

    assert unit.held_outlets == {"recycle": "q_recycle"}
    assert float(final_state.volume_m3) == pytest.approx(8.0 + (48.0 - 24.0 - 18.0) / 60.0, abs=1e-12)


def test_held_draw_reads_its_command_port() -> None:
    """A held draw adds its command input beside the held flow it is sampled onto."""
    unit, *_ = _recycle_vessel()

    assert {"q_recycle", "u_recycle"} <= set(unit.input_ports)


def test_held_draw_cannot_also_follow_a_stage_law() -> None:
    """One draw has one clock: a head-driven draw cannot also be held."""
    schema = ComponentSchema(("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.PROXY, "tracer"),))
    with pytest.raises(ValueError, match="held draw laws"):
        VariableHoldup(
            schema,
            inlets=("feed",),
            draws=("drain",),
            draw_laws={"drain": OrificeDraw()},
            held_draw_laws={"drain": ThrottledDraw()},
            context=PrescribedContext(pressure_pa=101_325.0),
        )


def test_held_draw_reads_no_inlet_so_it_can_close_a_loop() -> None:
    """The held flow comes from its sampled input alone; the interlocked draws still read inlet supply."""
    unit, *_ = _recycle_vessel()
    groups = {group.name: group for group in unit.evaluation_groups}

    assert groups["held_draw_flows"].reads == ()
    assert [field.port for field in groups["draw_flows"].outputs] == ["product"]
