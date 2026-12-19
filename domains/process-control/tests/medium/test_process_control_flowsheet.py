import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.flowsheet import Flowsheet, Mixer, Node, Port, Splitter, advance_unit, build_flowsheet
from process_control.integration_policy import IntegrationPolicy, ValidityRequirement, finite_only_policy
from process_control.integration_records import AdvanceStatus, check_result
from process_control.streams import Stream

TRACER = ComponentBasis("g/m3", Quantity.PROXY, "tracer")

SCHEMA = ComponentSchema(names=("c",), particulate=(False,), tss_factor=(0.0,), bases=(TRACER,))
LIQUID = PortSpec(SCHEMA, Phase.LIQUID)
CONTEXT = PrescribedContext(pressure_pa=101325.0)
TEMPERATURE_K = 288.15
FEED_FLOW = 1.0
FEED_CONCENTRATION = 10.0
RECYCLE_FLOW = 2.0
DECAY_RATE = 0.5


def _holding_tank_groups(feed: str) -> tuple[EvaluationGroup, ...]:
    """Outlet flow follows the feed, composition is the state, temperature and pressure are forwarded from the feed."""
    context = (StreamField.TEMPERATURE, StreamField.PRESSURE)
    return (
        EvaluationGroup("flow", outputs=(LocalField("out", StreamField.FLOW),), reads=(LocalField(feed, StreamField.FLOW),)),
        EvaluationGroup("composition", outputs=(LocalField("out", StreamField.COMPONENTS),), reads=(), reads_state=True),
        EvaluationGroup(
            "context", outputs=tuple(LocalField("out", kind) for kind in context), reads=tuple(LocalField(feed, kind) for kind in context)
        ),
    )


def _evaluate_holding_tank(group_name: str, feed: str, state: jax.Array, reads: Mapping[LocalField, jax.Array]) -> GroupResult:
    if group_name == "composition":
        return GroupResult((state,))
    group = {group.name: group for group in _holding_tank_groups(feed)}[group_name]
    return GroupResult(tuple(reads[read] for read in group.reads))


@dataclass(frozen=True)
class DecayParams:
    volume: float
    rate: float


@dataclass(frozen=True)
class DecayTank:
    """Constant-volume CSTR with first-order decay: outlet flow passes through, composition is the state."""

    input_ports: tuple[str, ...] = ()

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"in": LIQUID}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": LIQUID}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return _holding_tank_groups("in")

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self, group_name: str, state: jax.Array, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: DecayParams
    ) -> GroupResult:
        return _evaluate_holding_tank(group_name, "in", state, reads)

    def derivatives(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: DecayParams,
        outlets: Mapping[str, Stream],
    ) -> jax.Array:
        feed = inlets["in"]
        return feed.flow / params.volume * (feed.components - state) - params.rate * state

    def project(self, state: jax.Array, params: DecayParams) -> jax.Array:
        return jnp.maximum(state, 0.0)


@dataclass(frozen=True)
class SampledTank:
    """Holding tank whose outlet follows its feed; a sample inlet feeds its state but no outlet."""

    input_ports: tuple[str, ...] = ()

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": LIQUID, "sample": LIQUID}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": LIQUID}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return _holding_tank_groups("feed")

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self, group_name: str, state: jax.Array, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: None
    ) -> GroupResult:
        return _evaluate_holding_tank(group_name, "feed", state, reads)

    def derivatives(self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None, outlets: Mapping[str, Stream]) -> jax.Array:
        return inlets["sample"].flow * (inlets["sample"].components - state)

    def project(self, state: jax.Array, params: None) -> jax.Array:
        return state


@dataclass(frozen=True)
class BoundarySampler:
    def sample(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: object
    ) -> Mapping[str, jax.Array]:
        del inlets, inputs, params
        return {"held": state[0]}


@dataclass(frozen=True)
class ModeSampler:
    def sample(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: DecayParams
    ) -> Mapping[str, jax.Array]:
        del state, inlets, params
        return {"held": jnp.asarray(inputs["capacity_active"], dtype=jnp.float32)}


@dataclass(frozen=True)
class SampledRateTank(DecayTank):
    @override
    def derivatives(
        self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: DecayParams,
        outlets: Mapping[str, Stream],
    ) -> jax.Array:
        del state, inlets, params
        return inputs["held"][None]


def _liquid(flow: float, components: list[float], schema: ComponentSchema = SCHEMA) -> Stream:
    return Stream(
        flow=jnp.array(flow),
        components=jnp.array(components),
        temperature_k=jnp.array(TEMPERATURE_K),
        pressure_pa=jnp.array(101325.0),
        schema=schema,
        phase=Phase.LIQUID,
    )


TANK_PARAMS = DecayParams(volume=1.0, rate=DECAY_RATE)


def _feed(flow: float = FEED_FLOW) -> dict[str, Stream]:
    return {"influent": _liquid(flow, [FEED_CONCENTRATION])}


def _inputs(recycle: float = RECYCLE_FLOW) -> dict[str, jax.Array]:
    return {"q_recycle": jnp.array(recycle), "temperature_k": jnp.array(TEMPERATURE_K)}


def _recycle_plant() -> Flowsheet:
    tank = DecayTank()
    return build_flowsheet(
        nodes={
            "mix": Node(Mixer(LIQUID, ("feed", "recycle"), CONTEXT), None, inputs={"temperature_k": "temperature_k"}, policy=finite_only_policy()),
            "t1": Node(tank, TANK_PARAMS, policy=finite_only_policy()),
            "t2": Node(tank, TANK_PARAMS, policy=finite_only_policy()),
            "split": Node(Splitter(LIQUID, draws=("recycle",), remainder="effluent"), None, inputs={"recycle": "q_recycle"}, policy=finite_only_policy()),
        },
        connections=[
            (Port("mix", "out"), Port("t1", "in")),
            (Port("t1", "out"), Port("t2", "in")),
            (Port("t2", "out"), Port("split", "in")),
            (Port("split", "recycle"), Port("mix", "recycle")),
        ],
        inlets={"influent": Port("mix", "feed")},
        outlets={"effluent": Port("split", "effluent")},
    )


def _steady_state() -> dict[str, jax.Array]:
    # Tank balances Q (c_in - c) = k V c with c_in of tank 1 the flow-weighted feed and recycle.
    through_flow = FEED_FLOW + RECYCLE_FLOW
    damping = 1.0 + DECAY_RATE * TANK_PARAMS.volume / through_flow
    c1 = FEED_FLOW * FEED_CONCENTRATION / (damping * through_flow - RECYCLE_FLOW / damping)
    return {"t1": jnp.array([c1]), "t2": jnp.array([c1 / damping])}


def _empty_state() -> dict[str, jax.Array]:
    return {"t1": jnp.zeros(1), "t2": jnp.zeros(1)}


def _array(value: object) -> jax.Array:
    assert isinstance(value, jax.Array)
    return value


def _stack_arrays(*values: jax.Array) -> jax.Array:
    return jnp.stack(values)


def _allclose(first: jax.Array, second: jax.Array) -> jax.Array:
    return jnp.allclose(first, second, rtol=1e-12, atol=1e-12)


def _local_jacobian_diagonal(
    unit: DecayTank,
    state: jax.Array,
    inlets: Mapping[str, Stream],
    inputs: Mapping[str, jax.Array],
    params: DecayParams,
) -> jax.Array:
    def derivative(local_state: jax.Array) -> jax.Array:
        return unit.derivatives(local_state, inlets, inputs, params, {})

    jacobian = jax.jacfwd(derivative)(state)
    return jnp.diag(jacobian)


def _settle(plant: Flowsheet, inputs: dict[str, jax.Array]) -> tuple[Mapping[str, object], jax.Array]:
    """Settle for 100 h; also returns whether every hourly advance succeeded."""

    def advance(_: int, carry: tuple[Mapping[str, object], jax.Array]) -> tuple[Mapping[str, object], jax.Array]:
        result = plant.advance(carry[0], _feed(), inputs, jnp.array(1.0), 10, plant.initial_context({}))
        return result.state, carry[1] & (result.status == AdvanceStatus.SUCCESS)

    return jax.lax.fori_loop(0, 100, advance, (_empty_state(), jnp.array(True)))


class TestRhsEvaluation:
    def test_evaluation_carries_the_report_streams_and_diagnostics_at_the_same_state(self) -> None:
        """A stage evaluation exposes exactly what a report resolves at that state."""
        plant = _recycle_plant()
        state = _empty_state()

        evaluation = plant.evaluate_rhs(state, _feed(), _inputs())
        report = plant.report(state, _feed(), _inputs())

        assert evaluation.streams.keys() == report.streams.keys()
        for port, stream in report.streams.items():
            assert jnp.array_equal(evaluation.streams[port].flow, stream.flow)
            assert jnp.array_equal(evaluation.streams[port].components, stream.components)
        assert evaluation.diagnostics.keys() == report.diagnostics.keys()
        for key, value in report.diagnostics.items():
            assert jnp.array_equal(evaluation.diagnostics[key], value)

    def test_derivatives_are_the_evaluation_derivative(self) -> None:
        """The derivative contract returns the stage evaluation's derivative unchanged, under jit as well."""
        plant = _recycle_plant()
        state = _steady_state()

        evaluation = jax.jit(plant.evaluate_rhs)(state, _feed(), _inputs())
        derivatives = plant.derivatives(state, _feed(), _inputs())

        assert tuple(evaluation.derivative) == plant.stateful_nodes
        for name in plant.stateful_nodes:
            assert jnp.allclose(_array(evaluation.derivative[name]), _array(derivatives[name]))


class TestJointIntegration:
    def test_etd_diagonal_matches_each_unit_jacobian_with_frozen_inlets(self) -> None:
        """Shared two-tank units use their exact local Jacobian diagonals with routed streams frozen."""
        with jax.enable_x64(True):
            plant = _recycle_plant()
            state = _steady_state()
            inlets = _feed()
            inputs = _inputs()
            context = plant.initial_context({})
            system = plant._guarded_system(inlets, inputs)
            actual = system.diagonal(state, context)
            streams = plant.report(state, inlets, inputs).streams
            expected: dict[str, jax.Array] = {}
            for name in plant.stateful_nodes:
                node = plant.nodes[name]
                assert isinstance(node.unit, DecayTank)
                local_inlets = plant._inlets_of(name, streams, inlets)
                local_inputs = plant._inputs_of(name, inputs)
                expected[name] = _local_jacobian_diagonal(node.unit, state[name], local_inlets, local_inputs, node.params)
            expected_flat = ravel_pytree(expected)[0]

            assert jnp.array_equal(actual, expected_flat)

    def test_vmapped_etd_flowsheet_matches_unbatched_advances(self) -> None:
        """The grouped unit-local diagonal has x64 parity when advances are batched."""
        with jax.enable_x64(True):
            plant = _recycle_plant()
            context = plant.initial_context({})
            states = ({"t1": jnp.array([1.0]), "t2": jnp.array([2.0])}, {"t1": jnp.array([3.0]), "t2": jnp.array([4.0])})

            def one(state: Mapping[str, object]):
                return plant.advance(state, _feed(), _inputs(), 1 / 60, 1, context, integrator="etdrk4")

            expected = jax.tree.map(_stack_arrays, *(one(state) for state in states))
            batched_states = jax.tree.map(_stack_arrays, *states)
            actual = jax.jit(jax.vmap(one))(batched_states)

            parity = jax.tree.map(_allclose, actual, expected)

            assert all(bool(value) for value in jax.tree.leaves(parity))

    def test_recycle_steady_state_has_zero_derivatives(self) -> None:
        """The analytic recycle steady state is a fixed point of the joint ODE.

        A one-step recycle lag would leave a residual here, so this pins down the coupling.
        """
        derivatives = _recycle_plant().derivatives(_steady_state(), _feed(), _inputs())

        assert jnp.allclose(_array(derivatives["t1"]), 0.0, atol=1e-5)
        assert jnp.allclose(_array(derivatives["t2"]), 0.0, atol=1e-5)

    def test_integration_converges_to_the_analytic_steady_state(self) -> None:
        """Stepping from empty tanks reaches the recycle steady state."""
        plant = _recycle_plant()

        state, succeeded = jax.jit(_settle, static_argnums=0)(plant, _inputs())

        assert bool(succeeded)
        expected = _steady_state()
        assert jnp.allclose(_array(state["t1"]), expected["t1"], rtol=1e-4)
        assert jnp.allclose(_array(state["t2"]), expected["t2"], rtol=1e-4)

    def test_steady_state_balances_mass(self) -> None:
        """At steady state the feed load equals the effluent load plus what decays in the tanks."""
        state = _steady_state()

        report = _recycle_plant().report(state, _feed(), _inputs())

        effluent = report.outlets["effluent"]
        decayed = DECAY_RATE * TANK_PARAMS.volume * (state["t1"] + state["t2"])
        assert jnp.allclose(FEED_FLOW * FEED_CONCENTRATION, effluent.flow * effluent.components + decayed)

    def test_vmap_over_input_signals(self) -> None:
        """A batch of recycle flows integrates in one call, each matching its own unbatched run."""
        plant = _recycle_plant()
        recycles = jnp.array([0.5, 2.0, 4.0])

        def settle(recycle: jax.Array) -> tuple[Mapping[str, object], jax.Array]:
            return _settle(plant, {**_inputs(), "q_recycle": recycle})

        states, succeeded = jax.jit(jax.vmap(settle))(recycles)
        batched = _array(states["t2"])

        assert bool(jnp.all(succeeded))
        assert batched.shape == (3, 1)
        single = _array(_settle(plant, _inputs(4.0))[0]["t2"])
        assert jnp.allclose(batched[2], single, rtol=1e-5)

    def test_rejects_state_for_the_wrong_nodes(self) -> None:
        """Junctions carry no state, and every stateful node must be present."""
        with pytest.raises(ValueError, match="exactly the nodes"):
            _recycle_plant().derivatives({"t1": jnp.zeros(1)}, _feed(), _inputs())


class TestFlowConservation:
    def test_effluent_matches_influent_flow(self) -> None:
        """A constant-volume plant returns exactly the flow it receives, whatever circulates inside."""
        report = _recycle_plant().report(_steady_state(), _feed(), _inputs())

        assert jnp.allclose(report.outlets["effluent"].flow, FEED_FLOW)
        assert jnp.allclose(report.streams[Port("mix", "out")].flow, FEED_FLOW + RECYCLE_FLOW)
        assert jnp.allclose(report.split_deficits["split"], 0.0)

    def test_zero_flow_mixer_and_splitter_preserve_inventory(self) -> None:
        """Zero-flow junctions conserve their totals and leave a sampled tank inventory unchanged."""
        plant = build_flowsheet(
            nodes={
                "mix": Node(Mixer(LIQUID, ("feed", "recycle"), CONTEXT), None, inputs={"temperature_k": "temperature_k"}, policy=finite_only_policy()),
                "tank": Node(SampledTank(), None, policy=finite_only_policy()),
                "split": Node(Splitter(LIQUID, draws=("recycle",), remainder="effluent"), None, inputs={"recycle": "q_recycle"}, policy=finite_only_policy()),
            },
            connections=[
                (Port("mix", "out"), Port("tank", "feed")),
                (Port("tank", "out"), Port("split", "in")),
                (Port("split", "recycle"), Port("tank", "sample")),
            ],
            inlets={
                "feed": Port("mix", "feed"),
                "recycle": Port("mix", "recycle"),
            },
            outlets={"effluent": Port("split", "effluent")},
        )
        state = {"tank": jnp.array([7.0])}
        zero_stream = {name: _liquid(0.0, [12.0]) for name in ("feed", "recycle")}
        report = plant.report(state, zero_stream, _inputs(recycle=0.0))
        result = plant.advance(state, zero_stream, _inputs(recycle=0.0), jnp.array(1.0), 4, plant.initial_context({}))

        assert float(report.streams[Port("mix", "out")].flow) == 0.0
        assert float(report.outlets["effluent"].flow) == 0.0
        assert float(report.split_deficits["split"]) == 0.0
        assert int(result.status) == AdvanceStatus.SUCCESS
        assert jnp.array_equal(_array(result.state["tank"]), state["tank"])

    @pytest.mark.parametrize(("draw", "waste", "rest"), ((0.0, 0.0, 1.0), (1.0, 1.0, 0.0)))
    def test_splitter_handles_zero_and_full_draw(self, draw: float, waste: float, rest: float) -> None:
        """The split endpoints send all influent to the remainder or selected draw."""
        plant = build_flowsheet(
            nodes={"split": Node(Splitter(LIQUID, draws=("waste",), remainder="rest"), None, inputs={"waste": "waste"}, policy=finite_only_policy())},
            connections=[], inlets={"influent": Port("split", "in")},
            outlets={"waste": Port("split", "waste"), "rest": Port("split", "rest")},
        )
        report = plant.report({}, _feed(flow=1.0), {"waste": jnp.array(draw)})

        assert float(report.outlets["waste"].flow) == pytest.approx(waste)
        assert float(report.outlets["rest"].flow) == pytest.approx(rest)
        assert float(report.split_deficits["split"]) == pytest.approx(0.0)

    def test_infeasible_draw_reports_a_deficit(self) -> None:
        """A draw larger than the inflow is honoured, the remainder clamps at zero and the shortfall is reported."""
        plant = build_flowsheet(
            nodes={"split": Node(Splitter(LIQUID, draws=("waste",), remainder="rest"), None, inputs={"waste": "waste"}, policy=finite_only_policy())},
            connections=[],
            inlets={"influent": Port("split", "in")},
            outlets={"waste": Port("split", "waste"), "rest": Port("split", "rest")},
        )

        report = plant.report({}, _feed(flow=1.0), {"waste": jnp.array(1.5)})

        assert jnp.allclose(report.outlets["waste"].flow, 1.5)
        assert jnp.allclose(report.outlets["rest"].flow, 0.0)
        assert jnp.allclose(report.split_deficits["split"], 0.5)

    def test_negative_draw_is_refused(self) -> None:
        """A negative draw cannot push flow back into the splitter; it is clamped and reported as a deficit."""
        plant = build_flowsheet(
            nodes={"split": Node(Splitter(LIQUID, draws=("waste",), remainder="rest"), None, inputs={"waste": "waste"}, policy=finite_only_policy())},
            connections=[],
            inlets={"influent": Port("split", "in")},
            outlets={"waste": Port("split", "waste"), "rest": Port("split", "rest")},
        )

        report = plant.report({}, _feed(flow=1.0), {"waste": jnp.array(-1.0)})

        assert jnp.allclose(report.outlets["waste"].flow, 0.0)
        assert jnp.allclose(report.outlets["rest"].flow, 1.0)
        assert jnp.allclose(report.split_deficits["split"], 1.0)


class TestStandaloneUnit:
    def test_advance_unit_follows_the_exponential_solution(self) -> None:
        """A single tank with a constant feed relaxes exponentially to Q c_in / (Q + k V)."""
        feed = {"in": _liquid(2.0, [4.0])}
        rate = 2.0 / TANK_PARAMS.volume + DECAY_RATE
        steady = 2.0 * 4.0 / (2.0 + DECAY_RATE * TANK_PARAMS.volume)

        result = advance_unit(DecayTank(), jnp.zeros(1), feed, {}, TANK_PARAMS, jnp.array(1.0), 20, finite_only_policy())

        assert int(result.status) == AdvanceStatus.SUCCESS
        assert jnp.allclose(result.state, steady * (1.0 - jnp.exp(-rate)), rtol=1e-5)


class TestStepSampler:
    def test_sampled_input_is_held_for_the_whole_advance(self) -> None:
        """A sampler reads the boundary state once and its value stays fixed through all RK stages."""
        tank = SampledRateTank(input_ports=("held",))
        plant = build_flowsheet(
            {"tank": Node(tank, TANK_PARAMS, step_sampler=BoundarySampler(), sampled_inputs=("held",), policy=finite_only_policy())},
            [],
            {"influent": Port("tank", "in")},
            {"effluent": Port("tank", "out")},
        )

        result = plant.advance(
            {"tank": jnp.array([1.0])},
            _feed(),
            {},
            jnp.array(1.0),
            8,
            plant.initial_context({}),
        )

        assert jnp.allclose(_array(result.state["tank"]), jnp.array([2.0]), atol=1e-6)

    def test_finite_only_node_initializes_with_a_sampled_input_the_caller_omits(self) -> None:
        """Initial checks of a finite-only node read its state only, so a sampled input is not needed before stepping."""
        tank = SampledRateTank(input_ports=("held",))
        plant = build_flowsheet(
            {"tank": Node(tank, TANK_PARAMS, step_sampler=BoundarySampler(), sampled_inputs=("held",), policy=finite_only_policy())},
            [],
            {"influent": Port("tank", "in")},
            {"effluent": Port("tank", "out")},
        )
        state = {"tank": jnp.array([1.0])}

        initial = plant._guarded_system({"influent": _liquid(FEED_FLOW, [FEED_CONCENTRATION])}, {}).check(state, plant.initial_context({}))
        result = plant.advance(state, _feed(), {}, jnp.array(1.0), 8, plant.initial_context({}))

        assert not bool(initial.hard)
        assert int(result.status) == AdvanceStatus.SUCCESS

    def test_checked_node_sees_the_sample_its_advance_will_hold_before_stepping(self) -> None:
        """A node whose domain check reads its sampled input is checked on the boundary sample before any advance."""
        seen: list[jax.Array] = []

        def check(state: jax.Array, inputs: Mapping[str, jax.Array], params: DecayParams, current: Mapping[str, jax.Array]):
            seen.append(inputs["held"])
            return check_result((inputs["held"] < 0.0,))

        tank = SampledRateTank(input_ports=("held",))
        policy = IntegrationPolicy(("held_negative",), check)
        node = Node(tank, TANK_PARAMS, step_sampler=BoundarySampler(), sampled_inputs=("held",), policy=policy)
        plant = build_flowsheet({"tank": node}, [], {"influent": Port("tank", "in")}, {"effluent": Port("tank", "out")})
        state = {"tank": jnp.array([3.0])}

        initial = plant._guarded_system(_feed(), {}).check(state, plant.initial_context({}))
        result = plant.advance(state, _feed(), {}, jnp.array(1.0), 8, plant.initial_context({}))

        assert not bool(initial.hard)
        assert float(seen[0]) == 3.0
        assert int(result.status) == AdvanceStatus.SUCCESS

    def test_sampler_closing_a_loop_samples_before_its_return_resolves(self) -> None:
        """A sampled node whose own outlet returns to it is sampled without the unresolved return inlet."""
        plant = build_flowsheet(
            nodes={
                "tank": Node(
                    SampledTank(input_ports=("held",)), None, step_sampler=BoundarySampler(), sampled_inputs=("held",),
                    policy=finite_only_policy(),
                ),
                "split": Node(Splitter(LIQUID, draws=("effluent",), remainder="sample"), None, inputs={"effluent": "effluent"}, policy=finite_only_policy()),
            },
            connections=[(Port("tank", "out"), Port("split", "in")), (Port("split", "sample"), Port("tank", "sample"))],
            inlets={"influent": Port("tank", "feed")},
            outlets={"effluent": Port("split", "effluent")},
        )

        result = plant.advance({"tank": jnp.array([1.0])}, _feed(), {"effluent": jnp.array(0.5)}, jnp.array(1.0), 8, plant.initial_context({}))

        assert int(result.status) == AdvanceStatus.SUCCESS

    def test_sampler_reads_the_node_mode_from_the_context(self) -> None:
        """A sampler sees the node's persistent mode entries just as the node's own evaluation does."""
        node = Node(
            SampledRateTank(input_ports=("held", "capacity_active")),
            TANK_PARAMS,
            step_sampler=ModeSampler(),
            sampled_inputs=("held",),
            policy=_modal_policy({"capacity": "capacity_active"}),
        )
        plant = build_flowsheet({"tank": node}, [], {"influent": Port("tank", "in")}, {"effluent": Port("tank", "out")})

        result = plant.advance(
            {"tank": jnp.array([0.0])},
            _feed(),
            {},
            jnp.array(1.0),
            8,
            plant.initial_context({"tank.capacity": True}),
        )

        assert jnp.allclose(_array(result.state["tank"]), jnp.array([1.0]), atol=1e-6)


class TestBuildValidation:
    def test_cycle_through_an_unread_inlet_is_not_algebraic(self) -> None:
        """Only the inlets an outlet declares count: recycling into an inlet the outlet never reads is no loop."""
        plant = build_flowsheet(
            nodes={
                "tank": Node(SampledTank(), None, policy=finite_only_policy()),
                "split": Node(Splitter(LIQUID, draws=("effluent",), remainder="sample"), None, inputs={"effluent": "effluent"}, policy=finite_only_policy()),
            },
            connections=[
                (Port("tank", "out"), Port("split", "in")),
                (Port("split", "sample"), Port("tank", "sample")),
            ],
            inlets={"influent": Port("tank", "feed")},
            outlets={"effluent": Port("split", "effluent")},
        )

        report = plant.report({"tank": jnp.array([3.0])}, _feed(flow=2.0), {"effluent": jnp.array(1.5)})

        assert jnp.allclose(report.streams[Port("split", "sample")].flow, 0.5)
        assert jnp.allclose(report.outlets["effluent"].components, 3.0)

    def test_connection_between_reordered_schemas_is_rejected(self) -> None:
        """Equal-length schemas in different orders would silently swap components."""
        forward = ComponentSchema(names=("a", "b"), particulate=(False, False), tss_factor=(0.0, 0.0), bases=(TRACER,) * 2)
        backward = ComponentSchema(names=("b", "a"), particulate=(False, False), tss_factor=(0.0, 0.0), bases=(TRACER,) * 2)

        with pytest.raises(ValueError, match=r"schema mismatch: first\.out carries \('a', 'b'\) but second\.x expects \('b', 'a'\)"):
            build_flowsheet(
                nodes={
                    "first": Node(Mixer(PortSpec(forward, Phase.LIQUID), ("x",), CONTEXT), None, policy=finite_only_policy()),
                    "second": Node(Mixer(PortSpec(backward, Phase.LIQUID), ("x",), CONTEXT), None, policy=finite_only_policy()),
                },
                connections=[(Port("first", "out"), Port("second", "x"))],
                inlets={"influent": Port("first", "x")},
                outlets={"effluent": Port("second", "out")},
            )

    def test_external_inlet_with_another_schema_is_rejected(self) -> None:
        """An external stream must match the schema its inlet port expects."""
        other = ComponentSchema(names=("d",), particulate=(False,), tss_factor=(0.0,), bases=(TRACER,))
        influent = {"influent": _liquid(1.0, [1.0], schema=other)}

        with pytest.raises(ValueError, match="external inlet 'influent' carries"):
            _recycle_plant().report(_steady_state(), influent, _inputs())

    def test_flow_loop_through_a_tank_is_algebraic(self) -> None:
        """A tank breaks a composition loop but passes flow straight through, so recycling a remainder is a flow loop."""
        loop = r"cycle: mix\.flow reads split\.back\.flow .* split\.remainder_flow reads t1\.out\.flow .* t1\.flow reads mix\.out\.flow"
        with pytest.raises(ValueError, match=loop):
            build_flowsheet(
                nodes={
                    "mix": Node(Mixer(LIQUID, ("feed", "back"), CONTEXT), None, policy=finite_only_policy()),
                    "t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy()),
                    "split": Node(Splitter(LIQUID, draws=("out",), remainder="back"), None, policy=finite_only_policy()),
                },
                connections=[
                    (Port("mix", "out"), Port("t1", "in")),
                    (Port("t1", "out"), Port("split", "in")),
                    (Port("split", "back"), Port("mix", "back")),
                ],
                inlets={"influent": Port("mix", "feed")},
                outlets={"effluent": Port("split", "out")},
            )

    def test_dangling_inlet_is_rejected(self) -> None:
        """An inlet nothing feeds would be evaluated from nothing."""
        with pytest.raises(ValueError, match=r"unconnected inlets: t1\.in"):
            build_flowsheet(
                nodes={"t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
                connections=[],
                inlets={},
                outlets={"effluent": Port("t1", "out")},
            )

    def test_unconsumed_outlet_is_rejected(self) -> None:
        """An outlet that goes nowhere would silently drop its flow."""
        with pytest.raises(ValueError, match=r"unconnected outlets: t1\.out"):
            build_flowsheet(
                nodes={"t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
                connections=[],
                inlets={"influent": Port("t1", "in")},
                outlets={},
            )

    def test_unknown_port_is_rejected(self) -> None:
        """A misspelt port names the ports that do exist."""
        with pytest.raises(ValueError, match="has no outlet 'outlet'"):
            build_flowsheet(
                nodes={"t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
                connections=[],
                inlets={"influent": Port("t1", "in")},
                outlets={"effluent": Port("t1", "outlet")},
            )

    def test_double_feed_is_rejected(self) -> None:
        """Two streams into one inlet port would need an explicit mixer."""
        with pytest.raises(ValueError, match="connected twice"):
            build_flowsheet(
                nodes={"t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
                connections=[],
                inlets={"a": Port("t1", "in"), "b": Port("t1", "in")},
                outlets={"effluent": Port("t1", "out")},
            )

    def test_unknown_input_route_is_rejected(self) -> None:
        """Routing a signal to a port the unit does not read is a wiring mistake."""
        with pytest.raises(ValueError, match="no input ports"):
            build_flowsheet(
                nodes={"t1": Node(DecayTank(), TANK_PARAMS, inputs={"kla": "kla_1"}, policy=finite_only_policy())},
                connections=[],
                inlets={"influent": Port("t1", "in")},
                outlets={"effluent": Port("t1", "out")},
            )


def _single_node_plant(node: Node, port: str, outlet: str) -> Flowsheet:
    return build_flowsheet(nodes={"n": node}, connections=[], inlets={"influent": Port("n", port)}, outlets={"out": Port("n", outlet)})


def _modal_policy(modes: Mapping[str, str]) -> IntegrationPolicy[jax.Array, DecayParams]:
    return IntegrationPolicy(("never",), lambda state, inputs, params, current: check_result((jnp.array(False),)), modes=modes)


class TestIntegrationPolicies:
    def test_declared_validity_diagnostic_is_accepted(self) -> None:
        """A requirement naming a diagnostic its group declares builds."""
        splitter = Splitter(LIQUID, draws=("waste",), remainder="rest")
        policy = IntegrationPolicy[None, None](
            (), finite_only_policy().check_domain_state, validity=(ValidityRequirement("remainder_flow", "split_deficit"),)
        )

        plant = build_flowsheet(
            nodes={"n": Node(splitter, None, policy=policy)},
            connections=[],
            inlets={"influent": Port("n", "in")},
            outlets={"waste": Port("n", "waste"), "rest": Port("n", "rest")},
        )

        assert plant.nodes["n"].policy is policy

    @pytest.mark.parametrize(
        ("requirement", "message"),
        [
            (ValidityRequirement("missing", "split_deficit"), "unknown group"),
            (ValidityRequirement("remainder_flow", "missing"), "declares no diagnostic"),
        ],
    )
    def test_undeclared_validity_diagnostic_is_rejected(self, requirement: ValidityRequirement, message: str) -> None:
        """Validity is never inferred from diagnostic names, so a requirement must match a declaration."""
        policy = IntegrationPolicy[None, None]((), finite_only_policy().check_domain_state, validity=(requirement,))

        with pytest.raises(ValueError, match=message):
            build_flowsheet(
                nodes={"n": Node(Splitter(LIQUID, draws=("waste",), remainder="rest"), None, policy=policy)},
                connections=[],
                inlets={"influent": Port("n", "in")},
                outlets={"waste": Port("n", "waste"), "rest": Port("n", "rest")},
            )

    @pytest.mark.parametrize(("feed_flow", "succeeds"), [(FEED_FLOW, True), (jnp.nan, False)])
    def test_finite_only_node_rejects_an_interval_that_goes_nonfinite(self, feed_flow: float, succeeds: bool) -> None:
        """A finite-only node accepts a finite interval and reports one that drives its state non-finite."""
        plant = build_flowsheet(
            nodes={"t1": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
            connections=[],
            inlets={"influent": Port("t1", "in")},
            outlets={"effluent": Port("t1", "out")},
        )

        result = plant.advance({"t1": jnp.zeros(1)}, _feed(feed_flow), {}, 1.0, 10, plant.initial_context({}))

        assert (int(result.status) == AdvanceStatus.SUCCESS) is succeeds

    def test_mode_ports_are_keyed_by_node_and_mode(self) -> None:
        """A mode maps to the input port that carries it, qualified by its node."""
        node = Node(DecayTank(input_ports=("capacity_active",)), TANK_PARAMS, policy=_modal_policy({"capacity": "capacity_active"}))

        plant = _single_node_plant(node, "in", "out")

        assert plant.mode_ports == {"n.capacity": Port("n", "capacity_active")}

    def test_mode_on_an_unknown_port_is_rejected(self) -> None:
        """A mode must be carried by a port the unit reads."""
        node = Node(DecayTank(), TANK_PARAMS, policy=_modal_policy({"capacity": "capacity_active"}))

        with pytest.raises(ValueError, match="names input port"):
            _single_node_plant(node, "in", "out")

    def test_mode_port_cannot_also_carry_an_ordinary_signal(self) -> None:
        """A routed plant signal on a mode-owned port would collide with the mode."""
        node = Node(
            DecayTank(input_ports=("capacity_active",)),
            TANK_PARAMS,
            inputs={"capacity_active": "operator_flag"},
            policy=_modal_policy({"capacity": "capacity_active"}),
        )

        with pytest.raises(ValueError, match="also routed to signal"):
            _single_node_plant(node, "in", "out")

    def test_initial_context_holds_integer_modes_for_exactly_the_declared_set(self) -> None:
        """The context is built from explicit initial values and rejects missing or unknown modes."""
        node = Node(DecayTank(input_ports=("capacity_active",)), TANK_PARAMS, policy=_modal_policy({"capacity": "capacity_active"}))
        plant = _single_node_plant(node, "in", "out")

        context = plant.initial_context({"n.capacity": True})

        assert context.modes["n.capacity"].dtype == jnp.int32
        assert int(context.modes["n.capacity"]) == 1
        with pytest.raises(ValueError, match="initial modes must be exactly"):
            plant.initial_context({})


GAS_SCHEMA = ComponentSchema(
    names=("n2", "o2"),
    particulate=(False, False),
    tss_factor=(0.0, 0.0),
    bases=(ComponentBasis("mol/mol", Quantity.SPECIES, "N2"), ComponentBasis("mol/mol", Quantity.SPECIES, "O2")),
)
SEPARATOR_FIELDS = tuple(StreamField)


@dataclass(frozen=True, eq=False)
class Separator:
    """Stateless unit whose single solve sends a cut of its feed to `light` and the rest to `heavy`.

    Records each group it evaluates, so tests can count solves.
    """

    calls: list[str]
    input_ports: tuple[str, ...] = ("cut",)

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"in": LIQUID}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"light": LIQUID, "heavy": LIQUID}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup(
                "solve",
                outputs=tuple(LocalField(port, kind) for port in ("light", "heavy") for kind in SEPARATOR_FIELDS),
                reads=tuple(LocalField("in", kind) for kind in SEPARATOR_FIELDS),
                input_names=("cut",),
                diagnostic_names=("cut_used",),
            ),
        )

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self, group_name: str, state: None, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: None
    ) -> GroupResult:
        self.calls.append(group_name)
        feed = {kind: reads[LocalField("in", kind)] for kind in SEPARATOR_FIELDS}
        cut = jnp.clip(inputs["cut"], 0.0, 1.0)
        light = {**feed, StreamField.FLOW: cut * feed[StreamField.FLOW]}
        heavy = {**feed, StreamField.FLOW: (1.0 - cut) * feed[StreamField.FLOW]}
        return GroupResult(tuple(outlet[kind] for outlet in (light, heavy) for kind in SEPARATOR_FIELDS), (cut,))

    def derivatives(self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None, outlets: Mapping[str, Stream]) -> None:
        return None

    def project(self, state: None, params: None) -> None:
        return None


def _separator_plant(separator: Separator) -> Flowsheet:
    return build_flowsheet(
        nodes={"separator": Node(separator, None, inputs={"cut": "cut"}, policy=finite_only_policy()), "tank": Node(DecayTank(), TANK_PARAMS, policy=finite_only_policy())},
        connections=[(Port("separator", "light"), Port("tank", "in"))],
        inlets={"influent": Port("separator", "in")},
        outlets={"heavy": Port("separator", "heavy"), "effluent": Port("tank", "out")},
    )


@dataclass(frozen=True, eq=False)
class LedgeredSeparator(Separator):
    """A separator that ledgers its cut as if it were a rate, per hour."""

    @property
    def ledger_rates(self) -> Mapping[str, str]:
        return {"cut_used": "1/h"}


class TestUnitLedgers:
    def test_a_unit_ledgers_the_accepted_quadrature_of_its_rate_diagnostics(self) -> None:
        """A cut of 0.25 held for 2 h accumulates 0.5 in the node's own ledger."""
        plant = _separator_plant(LedgeredSeparator([]))

        result = plant.advance({"tank": jnp.array([1.0])}, _feed(flow=4.0), {"cut": jnp.array(0.25)}, jnp.array(2.0), 4, plant.initial_context({}))

        assert float(result.quadratures["separator"]["cut_used"]) == pytest.approx(0.5)

    def test_a_ledgered_rate_must_be_a_diagnostic(self) -> None:
        @dataclass(frozen=True, eq=False)
        class Misledgered(Separator):
            @property
            def ledger_rates(self) -> Mapping[str, str]:
                return {"flux": "1/h"}

        with pytest.raises(ValueError, match="none of its groups reports"):
            _separator_plant(Misledgered([]))


class TestPhaseAndContext:
    def test_connection_between_phases_is_rejected(self) -> None:
        """A gas outlet cannot feed a liquid inlet even when both carry the same component schema."""
        with pytest.raises(ValueError, match=r"phase mismatch: first\.out carries gas but second\.x expects liquid"):
            build_flowsheet(
                nodes={
                    "first": Node(Mixer(PortSpec(GAS_SCHEMA, Phase.GAS), ("x",), CONTEXT), None, policy=finite_only_policy()),
                    "second": Node(Mixer(PortSpec(GAS_SCHEMA, Phase.LIQUID), ("x",), CONTEXT), None, policy=finite_only_policy()),
                },
                connections=[(Port("first", "out"), Port("second", "x"))],
                inlets={"influent": Port("first", "x")},
                outlets={"effluent": Port("second", "out")},
            )

    def test_external_inlet_of_another_phase_is_rejected(self) -> None:
        """An external stream must arrive in the phase its inlet port expects."""
        influent = {"influent": dataclasses.replace(_liquid(1.0, [FEED_CONCENTRATION]), phase=Phase.GAS)}

        with pytest.raises(ValueError, match="external inlet 'influent' is gas"):
            _recycle_plant().report(_steady_state(), influent, _inputs())

    def test_prescribed_context_reaches_every_stream(self) -> None:
        """The mixer stamps the context temperature and pressure whatever its inlets carry, and the tanks and splitter pass them on."""
        inputs = {**_inputs(), "temperature_k": jnp.array(300.0)}

        report = _recycle_plant().report(_steady_state(), _feed(), inputs)

        assert len(report.streams) == 5
        for stream in report.streams.values():
            assert jnp.allclose(stream.temperature_k, 300.0)
            assert jnp.allclose(stream.pressure_pa, CONTEXT.pressure_pa)

    def test_splitter_forwards_each_inlet_field(self) -> None:
        """Every splitter outlet carries its inlet's composition, temperature and pressure; only flow is divided."""
        plant = build_flowsheet(
            nodes={"split": Node(Splitter(LIQUID, draws=("waste",), remainder="rest"), None, inputs={"waste": "waste"}, policy=finite_only_policy())},
            connections=[],
            inlets={"influent": Port("split", "in")},
            outlets={"waste": Port("split", "waste"), "rest": Port("split", "rest")},
        )
        influent = dataclasses.replace(_liquid(4.0, [6.0]), temperature_k=jnp.array(310.0), pressure_pa=jnp.array(2.0e5))

        report = plant.report({}, {"influent": influent}, {"waste": jnp.array(1.0)})

        for stream in report.outlets.values():
            assert jnp.allclose(stream.components, 6.0)
            assert jnp.allclose(stream.temperature_k, 310.0)
            assert jnp.allclose(stream.pressure_pa, 2.0e5)
        assert jnp.allclose(report.outlets["rest"].flow, 3.0)


class TestAtomicResolution:
    def test_coupled_group_is_solved_once_per_resolution(self) -> None:
        """One group owning both outlets' fields runs once per resolution, not once per field or outlet, and runs afresh each time."""
        calls: list[str] = []
        plant = _separator_plant(Separator(calls))
        state = {"tank": jnp.array([1.0])}

        first = plant.report(state, _feed(flow=4.0), {"cut": jnp.array(0.25)})
        assert calls == ["solve"]
        second = plant.report(state, _feed(flow=4.0), {"cut": jnp.array(0.75)})

        assert calls == ["solve", "solve"]
        assert jnp.allclose(first.outlets["heavy"].flow, 3.0)
        assert jnp.allclose(second.outlets["heavy"].flow, 1.0)

    def test_stateless_unit_needs_no_state_entry(self) -> None:
        """A stateless unit is declared so, not inferred from its type: the plant state holds only the tank, and derivatives read the separator's light outlet."""
        plant = _separator_plant(Separator([]))

        derivatives = plant.derivatives({"tank": jnp.array([1.0])}, _feed(flow=4.0), {"cut": jnp.array(0.5)})

        assert plant.stateful_nodes == ("tank",)
        light_flow = 2.0
        assert jnp.allclose(_array(derivatives["tank"]), light_flow * (FEED_CONCENTRATION - 1.0) - DECAY_RATE * 1.0)
        with pytest.raises(ValueError, match="exactly the nodes"):
            plant.derivatives({"tank": jnp.array([1.0]), "separator": jnp.zeros(1)}, _feed(), {"cut": jnp.array(0.5)})

    def test_report_diagnostics_come_from_the_same_solve(self) -> None:
        """The report's diagnostic is the one returned with the outlet fields, without solving the group again."""
        calls: list[str] = []
        plant = _separator_plant(Separator(calls))

        report = plant.report({"tank": jnp.array([1.0])}, _feed(flow=4.0), {"cut": jnp.array(1.5)})

        assert calls == ["solve"]
        assert jnp.allclose(report.diagnostics[("separator", "cut_used")], 1.0)
        assert jnp.allclose(report.streams[Port("separator", "light")].flow, 4.0)
