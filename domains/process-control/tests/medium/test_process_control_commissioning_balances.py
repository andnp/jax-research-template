from collections.abc import Mapping

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance.bound_model import BoundModelBuild, InventorySpec, InventoryTerm, TransferRoute
from process_control.acceptance.closure import inventory_closure
from process_control.authoring import Action, Equipment, EquipmentPort, Plant, Setting, Transfer, TransferTiming
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.inventory import HoldupState
from process_control.model import Params
from process_control.streams import Stream
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

INTERVALS = 5
FLOW_M3_PER_MIN = {"fresh": 0.6, "p12": 0.8, "recycle": 0.3, "product": 0.4}
SCHEMA = ComponentSchema(
    ("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.SPECIES, "tracer"),)
)


class _CommandedFlow:
    def flow_m3_per_s(self, head_m: jax.Array, command: jax.Array, params: object) -> jax.Array:
        del head_m
        if not isinstance(params, (jax.Array, float)):
            raise TypeError("commanded flow gain must be numeric")
        return command * params / 3600.0


def _initial_state(params: Params, inlets: Mapping[str, Stream], tracer_concentration: float = 0.0) -> Mapping[str, object]:
    del params, inlets
    return {
        "A": HoldupState(jnp.asarray(10.0), jnp.asarray([10.0 * tracer_concentration])),
        "B": HoldupState(jnp.asarray(8.0), jnp.asarray([8.0 * tracer_concentration])),
    }


def _build_constant_flow_recycle(
    tracer_concentration: float = 0.0,
) -> tuple[BoundModelBuild, dict[str, jax.Array], dict[str, jax.Array]]:
    temperature = Setting(293.15, "K")
    source = Equipment(
        "Feed",
        FeedSource(SCHEMA, 293.15, 101325.0),
        None,
        finite_only_policy(),
        {"flow": Action("fresh", "m3/h", 0.0, 100.0), "components": Setting(tracer_concentration, "kg/m3")},
    )
    vessel_a = VariableHoldup(
        SCHEMA,
        inlets=("fresh", "recycle"),
        draws=("p12",),
        held_draw_laws={"p12": _CommandedFlow()},
        context=PrescribedContext(101325.0),
    )
    vessel_b = VariableHoldup(
        SCHEMA,
        inlets=("p12",),
        draws=("recycle", "product"),
        held_draw_laws={"recycle": _CommandedFlow(), "product": _CommandedFlow()},
        context=PrescribedContext(101325.0),
    )
    params_a = HoldupParams(
        0.0,
        PrismaticGeometry(1.0),
        draw_law_params={"p12": 100.0},
    )
    params_b = HoldupParams(
        0.0,
        PrismaticGeometry(1.0),
        draw_law_params={
            "recycle": 100.0,
            "product": 100.0,
        },
    )
    equipment = (
        source,
        Equipment(
            "A", vessel_a, params_a, holdup_policy(vessel_a),
            {"u_p12": Action("p12", "dimensionless", 0.0, 1.0), "temperature_k": temperature},
        ),
        Equipment(
            "B", vessel_b, params_b, holdup_policy(vessel_b),
            {
                "u_recycle": Action("recycle", "dimensionless", 0.0, 1.0),
                "u_product": Action("product", "dimensionless", 0.0, 1.0),
                "temperature_k": temperature,
            },
        ),
    )
    plant = Plant(
        equipment,
        (
            Transfer(EquipmentPort("Feed", "out"), EquipmentPort("A", "fresh")),
            Transfer(EquipmentPort("A", "p12"), EquipmentPort("B", "p12"), TransferTiming.INTERVAL_START),
            Transfer(EquipmentPort("B", "recycle"), EquipmentPort("A", "recycle"), TransferTiming.INTERVAL_START),
        ),
        {},
        {"product": EquipmentPort("B", "product")},
    )
    def initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
        return _initial_state(params, inlets, tracer_concentration)

    model = plant.bind((60.0, "s"), 1, initial_state)
    model_params = model.default_params()
    # ParameterSpace rejects zero coordinates, so use the fixed wet floor as a zero-width coordinate.
    floor_path = next(
        jax.tree_util.keystr(path)
        for path, value in jax.tree_util.tree_leaves_with_path(model_params)
        if jax.tree_util.keystr(path).endswith("v_min_m3")
    )
    parameter_space = ParameterSpace(
        (ParameterCoordinate("fixed_wet_floor", floor_path, 0.0, 0.0, unit="m3", source="fixed test vessel floor"),),
        model_params,
    )
    build = BoundModelBuild(
        model,
        parameter_space,
        {},
        additional_inventory_specs={
            "plant.water": InventorySpec(
                "m3", (InventoryTerm("A.volume_m3"), InventoryTerm("B.volume_m3"))
            ),
            "plant.tracer": InventorySpec(
                "kg", (InventoryTerm("A.amount_coordinates", index=0), InventoryTerm("B.amount_coordinates", index=0))
            ),
        },
        additional_transfer_routes=(
            TransferRoute("plant.water", "Feed.out", "volume", "plant.water.in.fresh", 1.0, "m3"),
            TransferRoute("plant.water", "B.product", "volume", "plant.water.out.product", -1.0, "m3"),
            TransferRoute("plant.tracer", "Feed.out", "tracer", "plant.tracer.in.fresh", 1.0, "kg"),
            TransferRoute("plant.tracer", "B.product", "tracer", "plant.tracer.out.product", -1.0, "kg"),
        ),
    )
    hourly = {name: rate * 60.0 for name, rate in FLOW_M3_PER_MIN.items()}
    actions = {
        "fresh": jnp.full((INTERVALS,), hourly["fresh"]),
        "p12": jnp.full((INTERVALS,), hourly["p12"] / 100.0),
        "recycle": jnp.full((INTERVALS,), hourly["recycle"] / 100.0),
        "product": jnp.full((INTERVALS,), hourly["product"] / 100.0),
    }
    initial = {
        "A.volume_m3": jnp.asarray(10.0),
        "A.amount_coordinates": jnp.asarray([10.0 * tracer_concentration]),
        "B.volume_m3": jnp.asarray(8.0),
        "B.amount_coordinates": jnp.asarray([8.0 * tracer_concentration]),
    }
    return build, initial, actions


def test_bound_recycle_hand_check_closes_vessels_and_exposes_missing_route() -> None:
    """Plant.bind integrates constant recycle flows and G4 catches a missing vessel route.

    The expected water changes come directly from the roadmap hand-check.
    """
    with jax.enable_x64(True):
        build, initial, actions = _build_constant_flow_recycle()
        params = build.parameter_vector()
        state = build.initial_state(params.values, initial)
        transition = build.compile(params.values)
        keys = jax.random.split(jax.random.key(0), INTERVALS)
        expected_routes = {
            "A.water.in.fresh": 0.6,
            "A.water.in.recycle": 0.3,
            "A.water.out.p12": -0.8,
            "B.water.in.p12": 0.8,
            "B.water.out.recycle": -0.3,
            "B.water.out.product": -0.4,
            "plant.water.in.fresh": 0.6,
            "plant.water.out.product": -0.4,
        }
        for index in range(INTERVALS):
            step = transition(state, {name: values[index] for name, values in actions.items()}, {}, keys[index])
            assert all(bool(step.status[name]) for name in ("sensors_valid", "exogenous_valid", "plant_valid"))
            assert not bool(step.status["held"])
            for route, amount in expected_routes.items():
                assert float(step.transfers[route]) == pytest.approx(amount, abs=1e-6)
            state = step.state

        final = build.inventories(state)
        assert float(final["A.water"]) - 10.0 == pytest.approx(0.5, abs=1e-6)
        assert float(final["B.water"]) - 8.0 == pytest.approx(0.5, abs=1e-6)
        assert float(final["plant.water"]) - 18.0 == pytest.approx(1.0, abs=1e-6)

        water_scopes = {scope: routes for scope, routes in build.closure_scopes.items() if scope.endswith(".water")}
        correct = inventory_closure(
            build, params, initial=initial, actions=actions, exogenous={}, key=jax.random.key(1),
            scopes=water_scopes, thresholds={"water": 1e-6},
        )
        assert correct.verdict.value == "pass", correct.reason

        omitted = {
            **water_scopes,
            "A.water": tuple(route for route in water_scopes["A.water"] if route != "A.water.in.recycle"),
        }
        faulted = inventory_closure(
            build, params, initial=initial, actions=actions, exogenous={}, key=jax.random.key(1),
            scopes=omitted, thresholds={"water": 1e-6},
        )
        plant_only = inventory_closure(
            build, params, initial=initial, actions=actions, exogenous={}, key=jax.random.key(1),
            scopes={"plant.water": water_scopes["plant.water"]}, thresholds={"water": 1e-6},
        )
        assert faulted.verdict.value == "fail"
        assert "worst scope A.water" in faulted.reason
        assert plant_only.verdict.value == "pass", plant_only.reason


@pytest.mark.parametrize(("recycle_m3_per_min", "product_m3_per_min"), ((0.7, 0.0), (0.0, 0.7)))
def test_accepted_steps_keep_vessel_inventories_nonnegative_at_split_extremes(
    recycle_m3_per_min: float, product_m3_per_min: float
) -> None:
    """All-recycle and all-product splits keep both vessel volumes nonnegative at every accepted step."""
    with jax.enable_x64(True):
        build, initial, actions = _build_constant_flow_recycle()
        actions["recycle"] = jnp.full((INTERVALS,), recycle_m3_per_min * 60.0)
        actions["product"] = jnp.full((INTERVALS,), product_m3_per_min * 60.0)
        params = build.parameter_vector()
        state = build.initial_state(params.values, initial)
        transition = build.compile(params.values)
        keys = jax.random.split(jax.random.key(2), INTERVALS)

        for index in range(INTERVALS):
            step = transition(state, {name: values[index] for name, values in actions.items()}, {}, keys[index])
            assert not bool(step.status["held"])
            assert all(bool(step.status[name]) for name in ("sensors_valid", "exogenous_valid", "plant_valid"))
            state = step.state
            inventories = build.inventories(state)
            assert float(inventories["A.water"]) >= 0.0
            assert float(inventories["B.water"]) >= 0.0


def test_constant_flow_tracer_mass_matches_volume_times_concentration() -> None:
    """At a uniform 2 kg/m³, final tracer mass is 19 m³ × 2 kg/m³ = 38 kg."""
    with jax.enable_x64(True):
        build, initial, actions = _build_constant_flow_recycle(tracer_concentration=2.0)
        params = build.parameter_vector()
        state = build.initial_state(params.values, initial)
        transition = build.compile(params.values)
        keys = jax.random.split(jax.random.key(3), INTERVALS)
        expected_tracer_routes = {
            "A.tracer.in.fresh": 1.2,
            "A.tracer.in.recycle": 0.6,
            "A.tracer.out.p12": -1.6,
            "B.tracer.in.p12": 1.6,
            "B.tracer.out.recycle": -0.6,
            "B.tracer.out.product": -0.8,
            "plant.tracer.in.fresh": 1.2,
            "plant.tracer.out.product": -0.8,
        }

        for index in range(INTERVALS):
            step = transition(state, {name: values[index] for name, values in actions.items()}, {}, keys[index])
            assert not bool(step.status["held"])
            for route, amount in expected_tracer_routes.items():
                assert float(step.transfers[route]) == pytest.approx(amount, abs=1e-6)
            state = step.state

        final = build.inventories(state)
        assert float(final["A.water"]) == pytest.approx(10.5, abs=1e-6)
        assert float(final["B.water"]) == pytest.approx(8.5, abs=1e-6)
        assert float(final["A.tracer"]) == pytest.approx(10.5 * 2.0, abs=1e-6)
        assert float(final["B.tracer"]) == pytest.approx(8.5 * 2.0, abs=1e-6)
        assert float(final["plant.tracer"]) == pytest.approx(19.0 * 2.0, abs=1e-6)
