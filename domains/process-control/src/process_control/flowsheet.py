from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from numbers import Number
from typing import ClassVar, NamedTuple, Protocol, cast, runtime_checkable

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from process_control._jax_dataclass import jax_dataclass
from process_control.catalog_guidance import UnitGuidance
from process_control.conservation.transfers import gas_transfer_ledger, liquid_inlet_transfer_ledger, liquid_transfer_ledger
from process_control.event_registry import compile_registry
from process_control.events import EventPoint
from process_control.field_graph import CompiledGroups, External, GroupId, Source, compile_groups
from process_control.fields import (
    CONTEXT_TEMPERATURE,
    EvaluationGroup,
    FieldRef,
    GroupResult,
    LocalField,
    Phase,
    PortSpec,
    PrescribedContext,
    StreamField,
    validate_groups,
)
from process_control.integration import (
    DEFAULT_BUDGET,
    NONFINITE_STATE,
    PROJECTION,
    AdvanceBudget,
    GuardedSystem,
    Integrator,
    StageResult,
    StateCheck,
    colored_jvp_diagonal,
    state_check,
)
from process_control.integration import advance as advance_system
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import AdvanceResult, IntegrationContext, check_result, nonfinite_check
from process_control.ledger import LedgerSpec
from process_control.streams import Stream, mix_components
from process_control.unit_registry import validate_unit
from process_control.units.contract import ContinuousUnit, evaluate, outlet_streams, unit_outlets

type Signals = Mapping[str, jax.Array]


class Port(NamedTuple):
    node: str
    port: str

    def __str__(self) -> str:
        return f"{self.node}.{self.port}"


class StepInputSampler[S, P](Protocol):
    """Inputs held through the next advance, sampled from a node's boundary state.

    `inlets` holds the external inlets and those resolved before the node's first group; an inlet that closes a
    loop through the sampled node is absent, which is what lets a sampled flow break that loop.
    """

    def sample(
        self,
        state: S,
        inlets: Mapping[str, Stream],
        inputs: Signals,
        params: P,
    ) -> Mapping[str, jax.Array]: ...


@runtime_checkable
class DiagnosticLedgers(Protocol):
    """A unit whose named stage diagnostics are rates, in the given units, whose accepted quadratures are ledgered.

    They form one ledger named after the node, so a unit can account for flows that never leave through a port,
    such as a feed it mixes internally.
    """

    @property
    def ledger_rates(self) -> Mapping[str, str]: ...


@dataclass(frozen=True)
class SampledInputSpec:
    """The shape and units of an input port a unit samples itself, one unit per final-dimension column when a tuple."""

    shape: tuple[int, ...]
    unit: str | tuple[str, ...]

    def __post_init__(self) -> None:
        validate_unit(self.unit)
        if isinstance(self.unit, tuple) and (not self.shape or len(self.unit) != self.shape[-1]):
            raise ValueError("unit labels must match the final signal dimension")


@runtime_checkable
class SampledInputs(Protocol):
    """A unit that fills some of its own input ports once per interval from its boundary state."""

    @property
    def sampled_inputs(self) -> Mapping[str, SampledInputSpec]: ...

    def sample(self, state: object, inlets: Mapping[str, Stream], inputs: Signals, params: object) -> Mapping[str, jax.Array]: ...


@dataclass(frozen=True)
class ContinuousInput[S, P]:
    """An integrated state that supplies one routed signal during a flowsheet advance."""

    state_name: str
    signal: str
    state: S
    command: jax.Array
    params: P
    output: Callable[[S], jax.Array]
    derivative: Callable[[S, jax.Array, P, Mapping[str, jax.Array]], S]
    policy: IntegrationPolicy[S, P]
    initial_modes: Mapping[str, jax.Array | bool | int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy.validity or any(event.stage_reads for event in self.policy.events):
            raise ValueError("continuous input policies cannot declare group validity or stage-field reads")


FLOW = StreamField.FLOW
COMPONENTS = StreamField.COMPONENTS
SPLIT_DEFICIT = "split_deficit"


@dataclass(frozen=True)
class Mixer:
    """Stateless junction combining same-phase inlets into one outlet at a prescribed temperature and pressure."""

    CATALOG: ClassVar[UnitGuidance] = UnitGuidance(
        required_connections="Connect a source to every configured inlet name and supply the context temperature signal.",
        port_configuration="One liquid inlet per name in `inlets`; the liquid outlet is always `out`.",
        example="Mixer(PortSpec(SCHEMA, Phase.LIQUID), ('feed_a', 'feed_b'), PrescribedContext(pressure_pa=101325.0))",
        example_inlet_ports=("feed_a", "feed_b"),
        example_outlet_ports=("out",),
    )

    port: PortSpec
    inlets: tuple[str, ...]
    context: PrescribedContext

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(self.inlets, self.port)

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": self.port}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        flows = tuple(LocalField(name, FLOW) for name in self.inlets)
        compositions = tuple(LocalField(name, COMPONENTS) for name in self.inlets)
        return (
            EvaluationGroup("flow", outputs=(LocalField("out", FLOW),), reads=flows),
            EvaluationGroup("composition", outputs=(LocalField("out", COMPONENTS),), reads=flows + compositions),
            self.context.group(("out",)),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (CONTEXT_TEMPERATURE,)

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(self, group_name: str, state: None, reads: Mapping[LocalField, jax.Array], inputs: Signals, params: None) -> GroupResult:
        match group_name:
            case "flow":
                return GroupResult((jnp.sum(jnp.stack([reads[LocalField(name, FLOW)] for name in self.inlets])),))
            case "composition":
                flows = [reads[LocalField(name, FLOW)] for name in self.inlets]
                compositions = [reads[LocalField(name, COMPONENTS)] for name in self.inlets]
                return GroupResult((mix_components(self.port.phase, flows, compositions),))
            case "context":
                return self.context.evaluate(("out",), inputs)
            case _:
                raise ValueError(f"mixer has no group {group_name!r}")

    def derivatives(
        self, state: None, inlets: Mapping[str, Stream], inputs: Signals, params: None, outlets: Mapping[str, Stream]
    ) -> None:
        del outlets
        return None

    def project(self, state: None, params: None) -> None:
        return None


@dataclass(frozen=True)
class Splitter:
    """Stateless junction drawing input-set flows from its inlet; the remainder outlet takes the rest.

    Draws are clamped at zero but not capped by the inlet flow, because a cap inside a recycle is a
    genuine algebraic loop. The remainder is clamped at zero instead, and whatever the split could not
    honour is reported as its deficit. Every outlet carries the inlet's composition, temperature and pressure.
    """

    CATALOG: ClassVar[UnitGuidance] = UnitGuidance(
        required_connections="Connect one source to `in` and supply one draw command for every configured draw name.",
        port_configuration="The liquid inlet is always `in`; liquid outlets are the names in `draws` plus the configured `remainder` name.",
        example="Splitter(PortSpec(SCHEMA, Phase.LIQUID), ('recycle', 'product'), 'overflow')",
        example_inlet_ports=("in",),
        example_outlet_ports=("recycle", "product", "overflow"),
    )

    port: PortSpec
    draws: tuple[str, ...]
    remainder: str

    def __post_init__(self) -> None:
        names = (*self.draws, self.remainder)
        if len(set(names)) != len(names):
            raise ValueError(f"splitter outlet names must be unique: {names}")

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"in": self.port}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(self._outlets, self.port)

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        def forwarded(name: str, kind: StreamField) -> EvaluationGroup:
            return EvaluationGroup(name, outputs=tuple(LocalField(port, kind) for port in self._outlets), reads=(LocalField("in", kind),))

        return (
            EvaluationGroup("draw_flows", outputs=tuple(LocalField(name, FLOW) for name in self.draws), reads=(), input_names=self.draws),
            EvaluationGroup(
                "remainder_flow",
                outputs=(LocalField(self.remainder, FLOW),),
                reads=(LocalField("in", FLOW),),
                input_names=self.draws,
                diagnostic_names=(SPLIT_DEFICIT,),
            ),
            forwarded("composition", COMPONENTS),
            forwarded("temperature", StreamField.TEMPERATURE),
            forwarded("pressure", StreamField.PRESSURE),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return self.draws

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(self, group_name: str, state: None, reads: Mapping[LocalField, jax.Array], inputs: Signals, params: None) -> GroupResult:
        match group_name:
            case "draw_flows":
                return GroupResult(tuple(self._draws(inputs).values()))
            case "remainder_flow":
                draws = self._draws(inputs)
                inflow = reads[LocalField("in", FLOW)]
                refused = _total(draws[name] - inputs[name] for name in self.draws)
                deficit = refused + jnp.maximum(_total(draws.values()) - inflow, 0.0)
                return GroupResult((jnp.maximum(inflow - _total(draws.values()), 0.0),), (deficit,))
            case "composition":
                return GroupResult((reads[LocalField("in", COMPONENTS)],) * len(self._outlets))
            case "temperature":
                return GroupResult((reads[LocalField("in", StreamField.TEMPERATURE)],) * len(self._outlets))
            case "pressure":
                return GroupResult((reads[LocalField("in", StreamField.PRESSURE)],) * len(self._outlets))
            case _:
                raise ValueError(f"splitter has no group {group_name!r}")

    def derivatives(
        self, state: None, inlets: Mapping[str, Stream], inputs: Signals, params: None, outlets: Mapping[str, Stream]
    ) -> None:
        del outlets
        return None

    def project(self, state: None, params: None) -> None:
        return None

    @property
    def _outlets(self) -> tuple[str, ...]:
        return (*self.draws, self.remainder)

    def _draws(self, inputs: Signals) -> dict[str, jax.Array]:
        return {name: jnp.maximum(inputs[name], 0.0) for name in self.draws}


def _select[T](condition: jax.Array, on_true: T, on_false: T) -> T:
    def pick(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.where(condition, a, b)

    return jax.tree.map(pick, on_true, on_false)


def _total(flows: Iterable[jax.Array]) -> jax.Array:
    return sum(flows, jnp.zeros(()))


def _state_color_map[S](state: S) -> tuple[int, ...]:
    leaves = jax.tree.leaves(state)
    widths = tuple(leaf.shape[-1] for leaf in leaves if leaf.shape)
    next_color = max(widths, default=0)
    colors = []
    for leaf in leaves:
        if leaf.shape:
            width = leaf.shape[-1]
            colors.extend(index % width for index in range(prod(leaf.shape)))
        else:
            colors.append(next_color)
            next_color += 1
    return tuple(colors)


def _stack_arrays(*values: jax.Array) -> jax.Array:
    return jnp.stack(values)


def _unit_local_diagonal[S, P](
    unit: ContinuousUnit[S, P],
    state: S,
    inlets: Mapping[str, Stream],
    inputs: Signals,
    params: P,
) -> jax.Array:
    flat_state, unravel = ravel_pytree(state)
    colors = _state_color_map(state)

    def flat_derivative(values: jax.Array) -> jax.Array:
        unit_state = unravel(values)
        derivative = unit.derivatives(unit_state, inlets, inputs, params, unit_outlets(unit, unit_state, inlets, inputs, params))
        return ravel_pytree(derivative)[0]

    return colored_jvp_diagonal(flat_derivative, flat_state, colors)


@dataclass(frozen=True)
class Node[S, P]:
    """A unit placed in a flowsheet, with its parameters and the plant signals routed to its input ports.

    Input ports missing from `inputs` read the instance-scoped plant signal `node.port`. Explicit routes
    may share a signal when every consuming node declares that route. `policy` declares the node's
    numerical domain. A step sampler computes `sampled_inputs` once from the boundary state and holds them
    through the next advance.
    """

    unit: ContinuousUnit[S, P]
    params: P
    inputs: Mapping[str, str] = field(default_factory=dict)
    policy: IntegrationPolicy[S, P] = field(kw_only=True)
    step_sampler: StepInputSampler[S, P] | None = None
    sampled_inputs: tuple[str, ...] = ()


@jax_dataclass
class FlowsheetReport:
    """Every resolved stream, the external outlets among them, and each group diagnostic keyed by (node, name)."""

    outlets: dict[str, Stream]
    streams: dict[Port, Stream]
    split_deficits: dict[str, jax.Array]
    diagnostics: dict[tuple[str, str], jax.Array]


@jax_dataclass
class RhsEvaluation:
    """One transient stage evaluation: the plant derivative with the streams and diagnostics resolved for it."""

    derivative: Mapping[str, object]
    streams: dict[Port, Stream]
    diagnostics: dict[tuple[str, str], jax.Array]
    inlets: Mapping[str, Stream]


@dataclass(frozen=True, eq=False)
class Flowsheet:
    """A validated plant graph integrated as one coupled ODE over a mapping of node states.

    Build it with `build_flowsheet`. The plant state holds one entry per stateful node. Every resolution
    evaluates each compiled evaluation group once, in dependency order, and keeps nothing between calls.
    Hashed by identity so it can be a static argument to `jax.jit`.
    """

    nodes: Mapping[str, Node]
    sources: Mapping[Port, Port | str]
    external_inlets: Mapping[str, Port]
    external_outlets: Mapping[str, Port]
    routes: Mapping[str, Mapping[str, str]]
    groups: Mapping[GroupId, EvaluationGroup]
    plan: CompiledGroups
    ledgers: tuple[LedgerSpec[Mapping[str, object], "RhsEvaluation"], ...] = ()

    @property
    def stateful_nodes(self) -> tuple[str, ...]:
        return tuple(name for name, node in self.nodes.items() if node.unit.stateful)

    def evaluate_rhs(self, state: Mapping[str, object], inlets: Mapping[str, Stream], inputs: Signals) -> RhsEvaluation:
        """Resolve once at `state` and return the derivative with the streams and diagnostics it was computed from.

        A group failing a declared validity requirement hands downstream groups its declared placeholder
        outputs instead of its own, so invalid constitutive results never feed further physics.
        """
        streams, diagnostics = self._resolve(state, inlets, inputs, gated=True)
        derivative = {
            name: self.nodes[name].unit.derivatives(
                state[name],
                self._inlets_of(name, streams, inlets),
                self._inputs_of(name, inputs),
                self.nodes[name].params,
                self._outlets_of(name, streams),
            )
            for name in self.stateful_nodes
        }
        return RhsEvaluation(derivative, streams, diagnostics, inlets)

    def derivatives(self, state: Mapping[str, object], inlets: Mapping[str, Stream], inputs: Signals) -> Mapping[str, object]:
        return self.evaluate_rhs(state, inlets, inputs).derivative

    @property
    def mode_ports(self) -> dict[str, Port]:
        """The input port carrying each persistent mode, keyed `node.mode` in declaration order."""
        return {f"{name}.{mode}": Port(name, port) for name, node in self.nodes.items() for mode, port in node.policy.modes.items()}

    def initial_context(self, modes: Mapping[str, bool | int]) -> IntegrationContext:
        """Build the persistent context from explicit initial values for exactly the declared modes."""
        if set(modes) != set(self.mode_ports):
            raise ValueError(f"initial modes must be exactly {sorted(self.mode_ports)}, got {sorted(modes)}")
        return IntegrationContext({name: jnp.asarray(modes[name], dtype=jnp.int32) for name in self.mode_ports})

    def project(self, state: Mapping[str, object]) -> Mapping[str, object]:
        return {name: self.nodes[name].unit.project(state[name], self.nodes[name].params) for name in self.stateful_nodes}

    @property
    def check_names(self) -> tuple[str, ...]:
        """Every guard flag in reason-id order (reason i names entry i - 1): state checks first, then post-evaluation checks."""
        pre = (NONFINITE_STATE, *(f"{name}.{check}" for name, node in self.nodes.items() for check in node.policy.full_check_names))
        validity = tuple(f"{name}.{req.group}.{req.diagnostic}" for name, node in self.nodes.items() for req in node.policy.validity)
        return (*pre, *validity)

    def advance(
        self,
        state: Mapping[str, object],
        inlets: Mapping[str, Stream],
        inputs: Signals,
        dt: jax.Array | float,
        substeps: int,
        context: IntegrationContext,
        budget: AdvanceBudget = DEFAULT_BUDGET,
        integrator: Integrator = "rk4",
        observe_projection: Callable[[Mapping[str, object], Mapping[str, object]], Mapping[str, jax.Array]] | None = None,
        *,
        capture_substeps: bool = False,
        continuous_inputs: Mapping[str, ContinuousInput] | None = None,
    ) -> AdvanceResult[Mapping[str, object]]:
        """Advance the whole plant over dt with the guarded integrator, holding external inlets and signals constant.

        `context` carries the persistent modes, which reach their units' input ports and stay frozen within
        each smooth segment; step-sampled inputs are also frozen from the boundary state. Pass the returned
        context to the next call. `report` and `derivatives` read the same modes when given `inputs | context.modes`.
        When `capture_substeps` is true, the accepted state, context, and cumulative quadratures after each
        nominal substep are returned in fixed-shape arrays.
        """
        continuous = dict(continuous_inputs or {})
        mode_ports = dict(self.mode_ports)
        state_names = set(self.stateful_nodes)
        for key, signal in continuous.items():
            if key != signal.state_name or key in state_names or key in self.nodes:
                raise ValueError(f"continuous input key {key!r} must be its unique non-node state name")
            if signal.signal in self.mode_ports:
                raise ValueError(f"continuous input signal {signal.signal!r} collides with a persistent mode")
            if set(signal.initial_modes) != set(signal.policy.modes):
                raise ValueError(
                    f"continuous input {key!r} initial modes must be exactly {sorted(signal.policy.modes)}"
                )
            new_modes = {f"{key}.{mode}": Port(key, port) for mode, port in signal.policy.modes.items()}
            if set(mode_ports) & set(new_modes):
                raise ValueError(f"continuous input {key!r} declares duplicate mode names")
            mode_ports.update(new_modes)
            if signal.signal not in inputs:
                raise ValueError(f"continuous input signal {signal.signal!r} must be declared in flowsheet inputs")
        if set(context.modes) != set(self.mode_ports):
            raise ValueError(f"context must hold exactly the plant modes {sorted(self.mode_ports)}, got {sorted(context.modes)}")
        context_modes = dict(context.modes)
        clash = sorted(set(inputs) & set(mode_ports))
        if clash:
            raise ValueError(f"signals {clash} collide with persistent modes")
        dynamic_modes = {
            f"{key}.{mode}": jnp.asarray(signal.initial_modes[mode], dtype=jnp.int32)
            for key, signal in continuous.items()
            for mode in signal.policy.modes
        }
        current_context = IntegrationContext({**context_modes, **dynamic_modes})
        full_state = {**state, **{key: signal.state for key, signal in continuous.items()}}
        stage_inputs = {
            **inputs,
            **{signal.signal: signal.output(signal.state) for signal in continuous.values()},
        }
        sampled: dict[str, jax.Array] = {}
        if any(node.step_sampler is not None for node in self.nodes.values()):
            _, _, sampled = self._resolve_impl(
                state, inlets, {**stage_inputs, **current_context.modes}, sample_step_inputs=True
            )
        return advance_system(
            self._guarded_system(
                inlets,
                {**inputs, **sampled},
                observe_projection,
                continuous,
            ),
            full_state,
            current_context,
            dt,
            substeps,
            budget,
            integrator,
            capture_substeps=capture_substeps,
        )

    def report(self, state: Mapping[str, object], inlets: Mapping[str, Stream], inputs: Signals) -> FlowsheetReport:
        if any(node.step_sampler is not None for node in self.nodes.values()):
            streams, diagnostics, _ = self._resolve_impl(state, inlets, inputs, sample_step_inputs=True)
        else:
            streams, diagnostics = self._resolve(state, inlets, inputs)
        return FlowsheetReport(
            outlets={name: streams[port] for name, port in self.external_outlets.items()},
            streams=streams,
            split_deficits={node: value for (node, name), value in diagnostics.items() if name == SPLIT_DEFICIT},
            diagnostics=diagnostics,
        )

    def _resolve(
        self, state: Mapping[str, object], inlets: Mapping[str, Stream], inputs: Signals, gated: bool = False
    ) -> tuple[dict[Port, Stream], dict[tuple[str, str], jax.Array]]:
        streams, diagnostics, _ = self._resolve_impl(state, inlets, inputs, gated)
        return streams, diagnostics

    def _resolve_impl(
        self,
        state: Mapping[str, object],
        inlets: Mapping[str, Stream],
        inputs: Signals,
        gated: bool = False,
        sample_step_inputs: bool = False,
    ) -> tuple[dict[Port, Stream], dict[tuple[str, str], jax.Array], dict[str, jax.Array]]:
        if set(state) != set(self.stateful_nodes):
            raise ValueError(f"plant state must hold exactly the nodes {sorted(self.stateful_nodes)}, got {sorted(state)}")
        for name, port in self.external_inlets.items():
            expected = self.nodes[port.node].unit.inlet_ports[port.port]
            if name not in inlets:
                raise ValueError(f"missing external inlet {name!r}")
            if inlets[name].schema != expected.schema:
                raise ValueError(f"external inlet {name!r} carries {inlets[name].schema.names} but {port} expects {expected.schema.names}")
            if inlets[name].phase is not expected.phase:
                raise ValueError(f"external inlet {name!r} is {inlets[name].phase} but {port} expects {expected.phase}")

        values: dict[str, dict[LocalField, jax.Array]] = {name: {} for name in self.nodes}
        diagnostics: dict[tuple[str, str], jax.Array] = {}
        current_inputs = dict(inputs)
        sampled_signals: dict[str, jax.Array] = {}
        sampled_nodes: set[str] = set()
        for gid in self.plan.order:
            node, group = self.nodes[gid.node], self.groups[gid]
            if sample_step_inputs and gid.node not in sampled_nodes and node.step_sampler is not None:
                local_inputs = {
                    port: current_inputs[signal]
                    for port, signal in self.routes[gid.node].items()
                    if port not in node.sampled_inputs
                }
                local_inlets: dict[str, Stream] = {}
                for port in node.unit.inlet_ports:
                    source = self.sources[Port(gid.node, port)]
                    if isinstance(source, str):
                        local_inlets[port] = inlets[source]
                    elif all(LocalField(source.port, item) in values[source.node] for item in StreamField):
                        source_node = self.nodes[source.node]
                        local_inlets[port] = outlet_streams(
                            {source.port: source_node.unit.outlet_ports[source.port]}, values[source.node]
                        )[source.port]
                sampled = node.step_sampler.sample(
                    state[gid.node], local_inlets, local_inputs, node.params
                )
                if set(sampled) != set(node.sampled_inputs):
                    raise ValueError(
                        f"node {gid.node!r} sampler returned {sorted(sampled)}; expected {sorted(node.sampled_inputs)}"
                    )
                for port in node.sampled_inputs:
                    signal = self.routes[gid.node][port]
                    sampled_signals[signal] = sampled[port]
                current_inputs.update(sampled_signals)
                sampled_nodes.add(gid.node)
            reads = {
                read: self._source_value(source, values, inlets)
                for read, source in zip(group.reads, self.plan.sources[gid], strict=True)
            }
            group_inputs = {name: current_inputs[self.routes[gid.node][name]] for name in group.input_names}
            result = evaluate(node.unit, group, state.get(gid.node), reads, group_inputs, node.params)
            outputs = result.values
            for requirement in node.policy.validity if gated else ():
                if requirement.group == group.name and requirement.placeholder is not None:
                    valid = jnp.all(result.diagnostics[group.diagnostic_names.index(requirement.diagnostic)] != 0)
                    outputs = tuple(jnp.where(valid, value, safe) for value, safe in zip(outputs, requirement.placeholder(outputs), strict=True))
            values[gid.node].update(zip(group.outputs, outputs, strict=True))
            diagnostics.update(((gid.node, name), value) for name, value in zip(group.diagnostic_names, result.diagnostics, strict=True))

        streams = {
            Port(name, port): stream
            for name, node in self.nodes.items()
            for port, stream in outlet_streams(node.unit.outlet_ports, values[name]).items()
        }
        return streams, diagnostics, sampled_signals

    def _source_value(self, source: Source, values: Mapping[str, Mapping[LocalField, jax.Array]], inlets: Mapping[str, Stream]) -> jax.Array:
        if isinstance(source, External):
            external = self.sources[Port(source.inlet.node, source.inlet.port)]
            assert isinstance(external, str)
            return inlets[external].value(source.inlet.field)
        return values[source.node][LocalField(source.port, source.field)]

    def _inlets_of(self, name: str, streams: Mapping[Port, Stream], inlets: Mapping[str, Stream]) -> dict[str, Stream]:
        resolved: dict[str, Stream] = {}
        for port in self.nodes[name].unit.inlet_ports:
            source = self.sources[Port(name, port)]
            resolved[port] = inlets[source] if isinstance(source, str) else streams[source]
        return resolved

    def _outlets_of(self, name: str, streams: Mapping[Port, Stream]) -> dict[str, Stream]:
        return {port: streams[Port(name, port)] for port in self.nodes[name].unit.outlet_ports}

    def _inputs_of(self, name: str, inputs: Signals) -> dict[str, jax.Array]:
        return {port: inputs[signal] for port, signal in self.routes[name].items()}

    def _guarded_system(
        self,
        inlets: Mapping[str, Stream],
        inputs: Signals,
        observe_projection: Callable[[Mapping[str, object], Mapping[str, object]], Mapping[str, jax.Array]] | None = None,
        continuous_inputs: Mapping[str, ContinuousInput] | None = None,
    ) -> GuardedSystem[Mapping[str, object]]:
        """The plant as the integrator sees it: node checks in fixed order, witnesses for failing nodes, gated stages, ledgers and events."""
        dynamic = dict(continuous_inputs or {})
        policies = {name: node.policy for name, node in self.nodes.items()} | {
            name: signal.policy for name, signal in dynamic.items()
        }
        registry = compile_registry(policies)
        validity_count = sum(len(node.policy.validity) for node in self.nodes.values())
        pre_mask = (False, *(check in policy.continuation for policy in policies.values() for check in policy.full_check_names))
        stage_mask = pre_mask + (False,) * validity_count
        stage_reads = {name: tuple(read for event in policy.events for read in event.stage_reads) for name, policy in policies.items()}
        unit_groups: dict[int, list[str]] = {}
        for name in self.stateful_nodes:
            unit_groups.setdefault(id(self.nodes[name].unit), []).append(name)

        def plant_state(state: Mapping[str, object]) -> dict[str, object]:
            return {name: state[name] for name in self.stateful_nodes}

        def dynamic_modes(name: str, context: IntegrationContext) -> dict[str, jax.Array]:
            return {mode: context.modes[f"{name}.{mode}"] for mode in dynamic[name].policy.modes}

        unsampled = any(
            self.routes[name][port] not in inputs for name, node in self.nodes.items() for port in node.sampled_inputs
        )

        def signals(state: Mapping[str, object], context: IntegrationContext) -> dict[str, jax.Array]:
            outputs = {signal.signal: signal.output(state[name]) for name, signal in dynamic.items()}
            current = {**inputs, **outputs, **context.modes}
            if unsampled:
                # Checked before any advance (as at init), sample from this state so checks see what the advance will hold.
                current = {**self._resolve_impl(plant_state(state), inlets, current, sample_step_inputs=True)[2], **current}
            return current

        def dynamic_flags(
            state: Mapping[str, object], context: IntegrationContext, domain_only: bool
        ) -> tuple[jax.Array, ...]:
            flags = []
            for name, signal in dynamic.items():
                policy = signal.policy
                modes = dynamic_modes(name, context)
                result = (
                    policy.check_domain(state[name], {"command": signal.command}, signal.params, modes)
                    if domain_only
                    else policy.check(state[name], {"command": signal.command}, signal.params, modes)
                )
                if domain_only and policy.finite_state:
                    result = check_result((jnp.zeros((), bool), *result.failed))
                flags.extend(result.failed)
            return tuple(flags)

        def check(state: Mapping[str, object], context: IntegrationContext) -> StateCheck:
            current = signals(state, context)
            flags, _ = self._state_flags(plant_state(state), current, context)
            flags = (*flags, *dynamic_flags(state, context, domain_only=False))
            return state_check(check_result((nonfinite_check({NONFINITE_STATE: state}).failed[0], *flags)), pre_mask)

        def stage(state: Mapping[str, object], context: IntegrationContext) -> StageResult[Mapping[str, object]]:
            # Whole-state finiteness is left to the trial endpoint, which any nonfinite stage poisons.
            current = signals(state, context)
            plant = plant_state(state)
            flags, _ = self._state_flags(plant, current, context, domain_only=True)
            flags = (jnp.zeros((), bool), *flags, *dynamic_flags(state, context, domain_only=True))
            evaluation = self.evaluate_rhs(plant, inlets, current)
            derivatives = dict(evaluation.derivative)
            derivatives.update({
                name: signal.derivative(state[name], signal.command, signal.params, dynamic_modes(name, context))
                for name, signal in dynamic.items()
            })
            rates = {ledger.name: ledger.evaluate(plant, evaluation, current, context) for ledger in self.ledgers}
            return StageResult(
                derivatives,
                rates,
                state_check(check_result((*flags, *self._evaluation_flags(evaluation))), stage_mask),
            )

        def diagonal(state: Mapping[str, object], context: IntegrationContext) -> jax.Array:
            """Color each unit's derivative with its routed inlets frozen, omitting coupling between units."""
            current = signals(state, context)
            safe = self._sanitize(plant_state(state), self._state_flags(plant_state(state), current, context)[1])
            streams, _ = self._resolve(safe, inlets, current, gated=True)
            local_diagonals: dict[str, object] = {}
            for names in unit_groups.values():
                unit = self.nodes[names[0]].unit
                local_states = [safe[name] for name in names]
                local_inlets = [self._inlets_of(name, streams, inlets) for name in names]
                local_inputs = [self._inputs_of(name, current) for name in names]
                params = [self.nodes[name].params for name in names]

                can_batch = all(
                    isinstance(leaf, (jax.Array, jax.core.Tracer, Number))
                    for tree in params
                    for leaf in jax.tree.leaves(tree)
                )
                if len(names) > 1 and can_batch:
                    stacked = tuple(
                        jax.tree.map(_stack_arrays, *items)
                        for items in (local_states, local_inlets, local_inputs, params)
                    )
                    batched_diagonals = jax.vmap(_unit_local_diagonal, in_axes=(None, 0, 0, 0, 0))(
                        unit, *stacked
                    )
                    local_diagonals.update((name, batched_diagonals[index]) for index, name in enumerate(names))
                else:
                    local_diagonals.update(
                        (
                            name,
                            _unit_local_diagonal(unit, local_states[index], local_inlets[index], local_inputs[index], params[index]),
                        )
                        for index, name in enumerate(names)
                    )
            diagonals = {name: local_diagonals[name] for name in self.stateful_nodes}
            for name, signal in dynamic.items():
                dynamic_state = state[name]
                flat_state, unravel = ravel_pytree(dynamic_state)
                modes = dynamic_modes(name, context)

                def derivative(
                    values: jax.Array,
                    signal: ContinuousInput = signal,
                    unravel: Callable[[jax.Array], object] = unravel,
                    modes: Mapping[str, jax.Array] = modes,
                ) -> jax.Array:
                    return ravel_pytree(
                        signal.derivative(unravel(values), signal.command, signal.params, modes)
                    )[0]

                diagonals[name] = colored_jvp_diagonal(
                    derivative, flat_state, _state_color_map(dynamic_state)
                )
            return ravel_pytree(diagonals)[0]

        def event_point(state: Mapping[str, object], context: IntegrationContext) -> EventPoint:
            current = signals(state, context)
            plant = plant_state(state)
            safe = self._sanitize(plant, self._state_flags(plant, current, context)[1])
            fields: dict[str, dict[LocalField, jax.Array]] = {name: {} for name in self.nodes}
            if any(stage_reads.values()):
                streams, _ = self._resolve(safe, inlets, current, gated=True)
                for name, reads in stage_reads.items():
                    resolved = self._inlets_of(name, streams, inlets) if reads else {}
                    fields[name] = {read: resolved[read.port].value(read.field) for read in reads}
            return EventPoint(
                state={**{name: safe.get(name) for name in self.nodes}, **{name: state[name] for name in dynamic}},
                params={**{name: node.params for name, node in self.nodes.items()}, **{name: signal.params for name, signal in dynamic.items()}},
                context=context,
                inputs={**{name: self._inputs_of(name, current) for name in self.nodes}, **{name: {"command": signal.command} for name, signal in dynamic.items()}},
                fields={**fields, **{name: {} for name in dynamic}},
            )

        def surfaces(state: Mapping[str, object], context: IntegrationContext) -> jax.Array:
            return registry.surfaces(event_point(state, context))

        def event_times(state: Mapping[str, object], context: IntegrationContext) -> jax.Array:
            return registry.scheduled_times(event_point(state, context))

        def project(state: Mapping[str, object]) -> Mapping[str, object]:
            return {**self.project(plant_state(state)), **{name: state[name] for name in dynamic}}

        def observe(advanced: Mapping[str, object], projected: Mapping[str, object]) -> Mapping[str, jax.Array]:
            if observe_projection is None:
                return {}
            return observe_projection(plant_state(advanced), plant_state(projected))

        return GuardedSystem(
            stage,
            check,
            project,
            diagonal,
            registry,
            surfaces if registry.events else None,
            observe if observe_projection is not None else None,
            event_times if any(event.spec.time_to_crossing is not None for event in registry.events) else None,
        )

    def _state_flags(
        self, state: Mapping[str, object], signals: Signals, context: IntegrationContext, domain_only: bool = False
    ) -> tuple[tuple[jax.Array, ...], dict[str, jax.Array]]:
        """Every node's declared checks in node order, and which nodes fail a hard check."""
        flags: list[jax.Array] = []
        failed: dict[str, jax.Array] = {}
        for name, node in self.nodes.items():
            policy = node.policy
            if not policy.check_names and not policy.finite_state:
                continue
            modes = {mode: context.modes[f"{name}.{mode}"] for mode in policy.modes}
            check = policy.check_domain if domain_only else policy.check
            # Only domain checks read routed inputs; a finiteness-only node may route a sampled input absent before stepping.
            inputs = self._inputs_of(name, signals) if policy.check_names else {}
            result = check(state.get(name), inputs, node.params, modes)
            if domain_only and policy.finite_state:
                result = check_result((jnp.zeros((), bool), *result.failed))
            hard = jnp.asarray([check not in policy.continuation for check in policy.full_check_names], dtype=bool)
            flags.extend(result.failed)
            failed[name] = jnp.any(result.failed & hard)
        return tuple(flags), failed

    def _sanitize(self, state: Mapping[str, object], failed: Mapping[str, jax.Array]) -> dict[str, object]:
        """Swap each hard-failing node's state for its policy's witness, so masked lanes never evaluate outside the domain."""
        safe = dict(state)
        for name, flag in failed.items():
            witness = self.nodes[name].policy.witness
            if witness is None or name not in safe:
                continue
            safe[name] = _select(flag, witness(safe[name], self.nodes[name].params), safe[name])
        return safe

    def _evaluation_flags(self, evaluation: RhsEvaluation) -> tuple[jax.Array, ...]:
        validity = (
            ~jnp.all(evaluation.diagnostics[(name, req.diagnostic)] != 0) for name, node in self.nodes.items() for req in node.policy.validity
        )
        return tuple(validity)


UNIT = "unit"


def advance_unit[S, P](
    unit: ContinuousUnit[S, P],
    state: S,
    inlets: Mapping[str, Stream],
    inputs: Signals,
    params: P,
    dt: jax.Array | float,
    substeps: int,
    policy: IntegrationPolicy[S, P],
    budget: AdvanceBudget = DEFAULT_BUDGET,
    integrator: Integrator = "rk4",
) -> AdvanceResult[S]:
    """Advance one unit on its own with the guarded integrator, holding its inlets and inputs constant over dt.

    The unit runs as a one-node plant whose inlets and outlets are all external, so it is the same
    algorithm as a flowsheet advance. A policy declaring modes needs a flowsheet to carry them.
    """
    node = Node(
        unit,
        params,
        inputs={port: port for port in unit.input_ports},
        policy=policy,
    )
    plant = build_flowsheet(
        {UNIT: node}, [], {port: Port(UNIT, port) for port in unit.inlet_ports}, {port: Port(UNIT, port) for port in unit.outlet_ports}
    )
    result = plant.advance(
        {UNIT: state}, inlets, inputs, dt, substeps, plant.initial_context({}), budget, integrator
    )
    # The plant state erases node types; its only node holds this unit's S.
    unit_state = cast(S, result.state[UNIT])
    return AdvanceResult(unit_state, result.completed_time_h, result.status, result.quadratures, result.context, result.checks)


def build_flowsheet(
    nodes: Mapping[str, Node],
    connections: Sequence[tuple[Port, Port]],
    inlets: Mapping[str, Port],
    outlets: Mapping[str, Port],
    ledgers: Sequence[LedgerSpec[Mapping[str, object], RhsEvaluation]] = (),
) -> Flowsheet:
    """Validate a plant graph and compile the dependency order of its evaluation groups.

    `connections` are (outlet, inlet) pairs; `inlets` and `outlets` name the external streams and the
    node ports they feed or leave from. Every node inlet must be fed once and every node outlet consumed
    once, so the graph conserves flow. Connected ports must agree on schema and phase. `ledgers` declare
    the plant-level rates whose accepted quadratures an advance returns, keyed by ledger name.
    """
    routes = {name: _route(name, node) for name, node in nodes.items()}
    for name, node in nodes.items():
        _check_groups(name, node)
        _check_policy(name, node)

    sources: dict[Port, Port | str] = {}
    consumers: dict[Port, str] = {}
    for source, target in connections:
        _claim(consumers, _outlet(nodes, source), str(target))
        _claim(sources, _inlet(nodes, target), source)
        _check_compatible(source, nodes[source.node].unit.outlet_ports[source.port], target, nodes[target.node].unit.inlet_ports[target.port])
    for name, target in inlets.items():
        _claim(sources, _inlet(nodes, target), name)
    for name, source in outlets.items():
        _claim(consumers, _outlet(nodes, source), f"external outlet {name!r}")

    route_owners: dict[str, list[tuple[str, str]]] = {}
    for node_name, node_routes in routes.items():
        for port, signal in node_routes.items():
            route_owners.setdefault(signal, []).append((node_name, port))
    for signal, owners in route_owners.items():
        if len({node for node, _ in owners}) > 1 and any(port not in nodes[node].inputs for node, port in owners):
            raise ValueError(f"signal {signal!r} is read by multiple nodes and must be explicitly routed by each node: {owners}")

    unfed = [str(Port(name, port)) for name, node in nodes.items() for port in node.unit.inlet_ports if Port(name, port) not in sources]
    if unfed:
        raise ValueError(f"unconnected inlets: {', '.join(unfed)}; connect each with connections or declare it in inlets")
    unused = [str(Port(name, port)) for name, node in nodes.items() for port in node.unit.outlet_ports if Port(name, port) not in consumers]
    if unused:
        raise ValueError(f"unconnected outlets: {', '.join(unused)}; connect each or expose it in outlets")

    outlet_ledgers = [
        (
            liquid_transfer_ledger(f"{node}.{port}", Port(node, port), spec.schema)
            if spec.phase is Phase.LIQUID
            else gas_transfer_ledger(f"{node}.{port}", Port(node, port), spec.schema)
        )
        for node, graph_node in nodes.items()
        for port, spec in graph_node.unit.outlet_ports.items()
    ]
    inlet_ledgers = [
        liquid_inlet_transfer_ledger(
            f"{target.node}.{target.port}@in", name, target, nodes[target.node].unit.inlet_ports[target.port].schema
        )
        for name, target in inlets.items()
        if nodes[target.node].unit.inlet_ports[target.port].phase is Phase.LIQUID
    ]
    unit_ledgers = [
        _diagnostic_ledger(name, node.unit, node.unit.ledger_rates)
        for name, node in nodes.items()
        if isinstance(node.unit, DiagnosticLedgers)
    ]
    ledgers = (*outlet_ledgers, *inlet_ledgers, *unit_ledgers, *ledgers)
    names = [ledger.name for ledger in ledgers]
    if len(set(names)) != len(names) or PROJECTION in names:
        raise ValueError(f"ledger names must be unique and not {PROJECTION!r}: {names}")

    internal = {(inlet.node, inlet.port): (source.node, source.port) for inlet, source in sources.items() if isinstance(source, Port)}
    external = {FieldRef(port.node, port.port, kind) for port in inlets.values() for kind in StreamField}
    plan = compile_groups({name: node.unit.evaluation_groups for name, node in nodes.items()}, internal, external)
    groups = {GroupId(name, group.name): group for name, node in nodes.items() for group in node.unit.evaluation_groups}

    return Flowsheet(
        nodes=nodes,
        sources=sources,
        external_inlets=inlets,
        external_outlets=outlets,
        routes=routes,
        groups=groups,
        plan=plan,
        ledgers=tuple(ledgers),
    )


def _route(name: str, node: Node) -> dict[str, str]:
    """Each input port's plant signal; a mode-owned port reads its `node.mode` context entry instead."""
    unknown = set(node.inputs) - set(node.unit.input_ports)
    if unknown:
        raise ValueError(f"node {name!r} has no input ports {sorted(unknown)}; it has {list(node.unit.input_ports)}")
    modes = {port: f"{name}.{mode}" for mode, port in node.policy.modes.items()}
    return {port: modes.get(port, node.inputs.get(port, f"{name}.{port}")) for port in node.unit.input_ports}


def _diagnostic_ledger(
    name: str, unit: ContinuousUnit, ledger_rates: Mapping[str, str]
) -> LedgerSpec[Mapping[str, object], RhsEvaluation]:
    units = dict(ledger_rates)
    diagnostics = {diagnostic for group in unit.evaluation_groups for diagnostic in group.diagnostic_names}
    unknown = sorted(set(units) - diagnostics)
    if unknown:
        raise ValueError(f"node {name!r} ledgers rates {unknown} that none of its groups reports as diagnostics")

    def rates(state: Mapping[str, object], evaluation: RhsEvaluation, inputs: Mapping[str, jax.Array], context: IntegrationContext):
        del state, inputs, context
        return {rate: evaluation.diagnostics[(name, rate)] for rate in units}

    return LedgerSpec(name, units, rates)


def _check_groups(name: str, node: Node) -> None:
    unit = node.unit
    try:
        validate_groups(unit.evaluation_groups, unit.inlet_ports, unit.outlet_ports)
    except ValueError as error:
        raise ValueError(f"node {name!r}: {error}") from error
    for group in unit.evaluation_groups:
        unknown = sorted(set(group.input_names) - set(unit.input_ports))
        if unknown:
            raise ValueError(f"node {name!r}: group {group.name!r} reads undeclared input ports {unknown}")
    if bool(node.sampled_inputs) != (node.step_sampler is not None):
        raise ValueError(f"node {name!r}: sampled inputs require exactly one step sampler")
    unknown_sampled = sorted(set(node.sampled_inputs) - set(unit.input_ports))
    if unknown_sampled:
        raise ValueError(f"node {name!r}: sampler names undeclared input ports {unknown_sampled}")
    if len(set(node.sampled_inputs)) != len(node.sampled_inputs):
        raise ValueError(f"node {name!r}: sampled input ports must be unique")


def _check_policy(name: str, node: Node) -> None:
    unit, policy = node.unit, node.policy
    groups = {group.name: group for group in unit.evaluation_groups}
    for requirement in policy.validity:
        if requirement.group not in groups:
            raise ValueError(f"node {name!r}: validity requirement names unknown group {requirement.group!r}")
        if requirement.diagnostic not in groups[requirement.group].diagnostic_names:
            raise ValueError(f"node {name!r}: group {requirement.group!r} declares no diagnostic {requirement.diagnostic!r}")
    for mode, port in policy.modes.items():
        if port not in unit.input_ports:
            raise ValueError(f"node {name!r}: mode {mode!r} names input port {port!r}; the unit has {list(unit.input_ports)}")
        if port in node.inputs:
            raise ValueError(f"node {name!r}: mode {mode!r} owns input port {port!r}, which is also routed to signal {node.inputs[port]!r}")
    for event in policy.events:
        foreign = [str(read) for read in event.stage_reads if read.port not in unit.inlet_ports]
        if foreign:
            raise ValueError(f"node {name!r}: event {event.name!r} reads {foreign}, which are not inlet fields")


def _check_compatible(source: Port, carried: PortSpec, target: Port, expected: PortSpec) -> None:
    if carried.phase is not expected.phase:
        raise ValueError(
            f"phase mismatch: {source} carries {carried.phase} but {target} expects {expected.phase}; "
            "connect ports with the same phase or add an explicit phase-conversion unit"
        )
    if carried.schema != expected.schema:
        raise ValueError(
            f"schema mismatch: {source} carries {carried.schema.names} but {target} expects {expected.schema.names}; "
            "use matching component names and bases or add an explicit conversion unit"
        )


def _outlet(nodes: Mapping[str, Node], port: Port) -> Port:
    if port.node not in nodes:
        raise ValueError(f"unknown node {port.node!r} in {port}; correct Port.node or add that node to nodes")
    if port.port not in nodes[port.node].unit.outlet_ports:
        raise ValueError(f"node {port.node!r} has no outlet {port.port!r}; it has {list(nodes[port.node].unit.outlet_ports)}; choose one of these for Port.port")
    return port


def _inlet(nodes: Mapping[str, Node], port: Port) -> Port:
    if port.node not in nodes:
        raise ValueError(f"unknown node {port.node!r} in {port}; correct Port.node or add that node to nodes")
    if port.port not in nodes[port.node].unit.inlet_ports:
        raise ValueError(f"node {port.node!r} has no inlet {port.port!r}; it has {list(nodes[port.node].unit.inlet_ports)}; choose one of these for Port.port")
    return port


def _claim[V](claims: dict[Port, V], port: Port, claimant: V) -> None:
    if port in claims:
        raise ValueError(f"{port} is connected twice: to {claims[port]} and {claimant}")
    claims[port] = claimant
