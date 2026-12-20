"""Variable-volume, well-mixed liquid holdup with prescribed or head-driven draws and optional overflow.

State is the wet volume plus the chart's amount coordinates. All outlets carry the one well-mixed
concentration, so composition depends on state alone and no outlet reads an inlet; that is what lets a
recirculation loop through the holdup compile as an acyclic field graph. Head-driven draws evaluate from
the holdup's state at each integration stage. The overflow follows either a finite weir or a fixed-capacity
law whose boundary mode is a declared input, never a state leaf.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.catalog_guidance import CatalogParameterGuidance, ParameterInterval, UnitGuidance
from process_control.chemistry.fast_closure import FastReactionClosure
from process_control.components import ComponentSchema
from process_control.events import CrossingDirection, EventSpec, EventTolerance, Modes
from process_control.fields import CONTEXT_TEMPERATURE, EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.integration_policy import IntegrationPolicy
from process_control.integration_records import CheckResult, check_result
from process_control.inventory import HoldupState, IdentityChart, InventoryChart, inventory_balance, reconstruct
from process_control.streams import Stream
from process_control.unit_registry import SECONDS_PER_HOUR, label_for, unit_definition
from process_control.units.hydraulics import LevelGeometry, RectangularWeir, orifice_flow, throttled_flow, weir_overflow_m3_per_s
from process_control.units.reactive_cstr import Source

if TYPE_CHECKING:
    from process_control.authoring import Fitted

CAPACITY_ACTIVE = "capacity_active"
DRAW_INTERLOCK = "draw_interlock"


class OverflowLaw(Enum):
    """A weir discharging the head over its crest, or a rigid capacity spilling whatever cannot be stored."""

    WEIR = "weir"
    CAPACITY = "capacity"


@jax_dataclass
class HoldupParams:
    """Wet-domain minimum volume, overflow geometry/capacity and relative wet-interlock release margin."""

    v_min_m3: jax.Array | float
    geometry: LevelGeometry | None = None
    weir: RectangularWeir | None = None
    capacity_m3: jax.Array | float | None = None
    release_fraction: jax.Array | float = 1e-3
    draw_law_params: Mapping[str, object] = field(default_factory=dict)


class HeadDrivenDraw(Protocol):
    """A draw law evaluated from a holdup's stage head and its declared parameters."""

    def flow_m3_per_s(self, head_m: jax.Array, params: object) -> jax.Array: ...


class HeldDrawLaw(Protocol):
    """A draw law sampled once per control interval from the boundary head and the draw's command."""

    def flow_m3_per_s(self, head_m: jax.Array, command: jax.Array, params: object) -> jax.Array: ...


@jax_dataclass
class OrificeDrawParams:
    cd: jax.Array | float | Fitted
    diameter_m: jax.Array | float


@dataclass(frozen=True)
class OrificeDraw:
    def flow_m3_per_s(self, head_m: jax.Array, params: object) -> jax.Array:
        if not isinstance(params, OrificeDrawParams):
            raise TypeError("orifice draw requires OrificeDrawParams")
        if not isinstance(params.cd, (jax.Array, float)):
            raise TypeError("Fitted orifice parameters must be resolved by Plant.compile before evaluation")
        return orifice_flow(params.cd, params.diameter_m, head_m)


@jax_dataclass
class ThrottledDrawParams:
    coefficient: jax.Array | float | Fitted
    rated_flow_m3_per_s: jax.Array | float
    reference_head_m: jax.Array | float


@dataclass(frozen=True)
class ThrottledDraw:
    def flow_m3_per_s(self, head_m: jax.Array, command: jax.Array, params: object) -> jax.Array:
        if not isinstance(params, ThrottledDrawParams):
            raise TypeError("throttled draw requires ThrottledDrawParams")
        if not isinstance(params.coefficient, (jax.Array, float)):
            raise TypeError("Fitted throttled-draw parameters must be resolved by Plant.compile before evaluation")
        return throttled_flow(params.coefficient, command, params.rated_flow_m3_per_s, head_m, params.reference_head_m)


class Hydraulics(NamedTuple):
    """Realized outlet flows in m³/h: one per draw in declared order, and the overflow."""

    draws: jax.Array
    overflow: jax.Array


def draw_signal(draw: str) -> str:
    """The plant signal (m³/h) prescribing the named draw."""
    return f"q_{draw}"


def command_signal(draw: str) -> str:
    """The plant signal commanding the named held draw's law."""
    return f"u_{draw}"


def load_signal(load: str) -> str:
    """The plant signal (amount/h per component, physical basis) prescribing the named load."""
    return f"n_{load}"


def _load_unit(unit: str) -> str:
    definition = unit_definition(unit)
    dimensions = {
        "mass_concentration": "mass_flow",
        "molar_concentration": "molar_flow",
        "equivalent_concentration": "equivalent_flow",
    }
    base, bracket, qualifier = definition.dimension.partition("[")
    flow_base = dimensions.get(base)
    if flow_base is None:
        raise ValueError(f"cannot derive load unit from component basis {unit!r}")
    if flow_base == "equivalent_flow" and not bracket:
        flow_base = "equivalent_flow[charge]"
        bracket, qualifier = "", ""
    dimension = f"{flow_base}{bracket}{qualifier}"
    return label_for(dimension, definition.scale / SECONDS_PER_HOUR)


@dataclass(frozen=True)
class VariableHoldup:
    """Well-mixed liquid inventory fed by ordered `inlets`, drained by prescribed or head-driven draws.

    Prescribed draw flows come from their `q_<draw>` signals without capping against the contents, so a draw above the
    feed drains storage. A draw in `draw_laws` instead follows its declared head law from the holdup's stage state.
    A draw in `held_draw_laws` is sampled once per control interval from the boundary head and its `u_<draw>`
    command, then held on its `q_<draw>` input through the interval; `held_outlets` names those ports. A held
    flow reads no inlet, so it can close a loop between holdups; it is not interlocked, and a held draw that
    empties the holdup fails its wet-volume check. Every other draw is interlocked unless listed in `recycle_draws`, which names flows
    returned to this holdup and therefore removing no net volume. At the wet level the `draw_interlock` mode
    scales service draws proportionally to positive inlet supply; releasing that interlock requires commanded
    net inflow to exceed `release_fraction` of positive inlet supply. Under the weir law the overflow follows from the stored volume over the weir in
    `HoldupParams`, a head over the crest rather than a hard capacity. Under the capacity law it is zero
    until the `capacity_active` mode holds, then spills the positive net inflow so the volume stays at the
    boundary; reaching and leaving the boundary are events of `holdup_policy`. Each of the `loads` is a
    prescribed amount inflow that carries no volume. Every bound source
    is evaluated on the reconstructed full physical concentration and its rate multiplied by the volume
    once. The chart stores either the full inventories or an invariant reduction. Outlets leave at the
    prescribed `context`, whose Kelvin temperature signal is also what the sources receive.
    """

    CATALOG: ClassVar[UnitGuidance] = UnitGuidance(
        required_connections="Connect sources to configured inlets and sinks to each draw plus any overflow; provide temperature context and prescribed draw/load signals.",
        port_configuration="Liquid inlets follow `inlets`; liquid outlets are `draws` plus the optional `overflow` name.",
        example="VariableHoldup(SCHEMA, inlets=('feed',), draws=('drain',), context=PrescribedContext(pressure_pa=101325.0))",
        example_inlet_ports=("feed",),
        example_outlet_ports=("drain",),
        parameters=(
            CatalogParameterGuidance(
                path="v_min_m3",
                quantity="minimum wet volume",
                unit="m3",
                physical_domain=ParameterInterval(lower=0.0, lower_inclusive=True),
                physical_domain_reason="A volume floor cannot be negative; no finite equipment design limit is declared.",
            ),
            CatalogParameterGuidance(
                path="release_fraction",
                quantity="relative draw-interlock release margin",
                unit="dimensionless",
                physical_domain=ParameterInterval(lower=0.0, lower_inclusive=True),
                physical_domain_reason="The margin is a nonnegative multiplier of positive inlet supply; no upper physical limit is specified.",
            ),
        ),
    )

    schema: ComponentSchema
    inlets: tuple[str, ...]
    draws: tuple[str, ...]
    overflow: str | None = None
    sources: tuple[Source, ...] = ()
    chart: InventoryChart = field(default_factory=IdentityChart)
    overflow_law: OverflowLaw = OverflowLaw.WEIR
    recycle_draws: tuple[str, ...] = ()
    draw_laws: Mapping[str, HeadDrivenDraw] = field(default_factory=dict)
    held_draw_laws: Mapping[str, HeldDrawLaw] = field(default_factory=dict)
    loads: tuple[str, ...] = ()
    context: PrescribedContext = field(kw_only=True)

    def __post_init__(self) -> None:
        if not self.inlets:
            raise ValueError("VariableHoldup.inlets must name at least one inlet port")
        outlets = self.outlets
        if not outlets:
            raise ValueError("VariableHoldup needs at least one draw or an overflow outlet")
        if len(set(self.inlets)) != len(self.inlets) or len(set(outlets)) != len(outlets):
            raise ValueError(f"inlet names {self.inlets} and outlet names {outlets} must each be unique")
        for source in self.sources:
            if source.schema != self.schema:
                raise ValueError(f"a source bound to {source.schema.names} cannot act on a holdup carrying {self.schema.names}")
        if not set(self.recycle_draws) <= set(self.draws):
            raise ValueError(f"recycle draws {self.recycle_draws} must be among the draws {self.draws}")
        unknown_laws = set(self.draw_laws).difference(self.draws)
        if unknown_laws:
            raise ValueError(f"head-driven draw laws {sorted(unknown_laws)} must name declared draws {self.draws}")
        recycled_laws = set(self.draw_laws).intersection(self.recycle_draws)
        if recycled_laws:
            raise ValueError(f"head-driven draws cannot also be recycle draws: {sorted(recycled_laws)}")
        held = set(self.held_draw_laws)
        if not held <= set(self.draws).difference(self.draw_laws, self.recycle_draws):
            raise ValueError(f"held draw laws {sorted(held)} must name draws that are neither head-driven nor recycle draws")
        if self.overflow_law is OverflowLaw.CAPACITY and self.overflow is None:
            raise ValueError("VariableHoldup.overflow must name an overflow outlet when overflow_law is CAPACITY")

    @property
    def outlets(self) -> tuple[str, ...]:
        return (*self.draws, *((self.overflow,) if self.overflow is not None else ()))

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(self.inlets, PortSpec(self.schema, Phase.LIQUID))

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(self.outlets, PortSpec(self.schema, Phase.LIQUID))

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        groups: list[EvaluationGroup] = []
        capacity_with_draws = self.overflow_law is OverflowLaw.CAPACITY and self.overflow is not None and bool(self.draws)
        if self.overflow_law is OverflowLaw.CAPACITY and self.overflow is not None and self.draws:
            groups.append(
                EvaluationGroup(
                    "capacity_overflow",
                    outputs=(
                        *(LocalField(draw, StreamField.FLOW) for draw in self._stage_draws),
                        LocalField(self.overflow, StreamField.FLOW),
                    ),
                    reads=self._inlet_flow_fields,
                    input_names=(*self._draw_inputs, CAPACITY_ACTIVE),
                    reads_state=bool(self.draw_laws),
                )
            )
        elif self._interlocked_draws:
            groups.append(
                EvaluationGroup(
                    "draw_flows",
                    outputs=tuple(LocalField(draw, StreamField.FLOW) for draw in self._interlocked_draws),
                    reads=self._inlet_flow_fields,
                    input_names=self._draw_inputs,
                    reads_state=bool(self.draw_laws),
                )
            )
        if self.recycle_draws and not capacity_with_draws:
            groups.append(
                EvaluationGroup(
                    "recycle_draw_flows",
                    outputs=tuple(LocalField(draw, StreamField.FLOW) for draw in self.recycle_draws),
                    reads=(),
                    input_names=tuple(draw_signal(draw) for draw in self.recycle_draws),
                )
            )
        if self.held_draw_laws:
            groups.append(
                EvaluationGroup(
                    "held_draw_flows",
                    outputs=tuple(LocalField(draw, StreamField.FLOW) for draw in self.held_draw_laws),
                    reads=(),
                    input_names=tuple(self.held_outlets.values()),
                )
            )
        if self.overflow is not None and self.overflow_law is OverflowLaw.WEIR:
            groups.append(EvaluationGroup("weir_flow", outputs=(LocalField(self.overflow, StreamField.FLOW),), reads=(), reads_state=True))
        if self.overflow is not None and self.overflow_law is OverflowLaw.CAPACITY and not self.draws:
            groups.append(
                EvaluationGroup(
                    "capacity_overflow",
                    outputs=(LocalField(self.overflow, StreamField.FLOW),),
                    reads=self._inlet_flow_fields,
                    input_names=(CAPACITY_ACTIVE,),
                )
            )
        groups.append(
            EvaluationGroup(
                "composition", outputs=tuple(LocalField(outlet, StreamField.COMPONENTS) for outlet in self.outlets), reads=(), reads_state=True
            )
        )
        groups.append(self.context.group(self.outlets))
        return tuple(groups)

    @property
    def input_ports(self) -> tuple[str, ...]:
        signals = tuple(dict.fromkeys(signal for source in self.sources for signal in source.signals))
        loads = tuple(load_signal(load) for load in self.loads)
        commands = tuple(command_signal(draw) for draw in self.held_draw_laws)
        return (*self._draw_inputs, *commands, *loads, *signals, CONTEXT_TEMPERATURE, *self._mode_ports)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        fields = {
            name: InputFieldSpec((), "dimensionless" if name == DRAW_INTERLOCK else "m3/h")
            for name in self._draw_inputs
        }
        fields.update({command_signal(draw): InputFieldSpec((), "dimensionless") for draw in self.held_draw_laws})
        fields.update({
            load_signal(load): InputFieldSpec((len(self.schema.names),), tuple(_load_unit(basis.unit) for basis in self.schema.bases))
            for load in self.loads
        })
        fields.update({name: InputFieldSpec((), "dimensionless") for name in self._mode_ports})
        fields[CONTEXT_TEMPERATURE] = InputFieldSpec((), "K")
        for source in self.sources:
            for name, spec in source.signal_fields.items():
                if name in fields and fields[name] != spec:
                    raise ValueError(f"source signal {name!r} has conflicting input field units")
                fields[name] = spec
        return fields

    @property
    def held_outlets(self) -> Mapping[str, str]:
        """Each held draw mapped to the input port its interval-start sample is held on."""
        return {draw: draw_signal(draw) for draw in self.held_draw_laws}

    def sample(self, state: HoldupState, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: HoldupParams) -> Mapping[str, jax.Array]:
        """Held draw flows (m³/h) from the boundary head and each draw's command, fixed for the coming interval."""
        del inlets
        head = self._head_m(state, params)
        return {
            draw_signal(draw): jnp.maximum(
                law.flow_m3_per_s(head, inputs[command_signal(draw)], params.draw_law_params[draw]) * SECONDS_PER_HOUR, 0.0
            )
            for draw, law in self.held_draw_laws.items()
        }

    @property
    def stateful(self) -> bool:
        return True

    def initial_state(self, volume_m3: float, amounts: jax.Array) -> HoldupState:
        """State holding `volume_m3` and the physical inventories `amounts` in the chart's coordinates."""
        return HoldupState(jnp.asarray(volume_m3), self.chart.coordinates(amounts))

    @property
    def mode_ports(self) -> dict[str, str]:
        """Each boundary mode this holdup reads, mapped to the input port carrying it."""
        return {mode: mode for mode in self._mode_ports}

    def hydraulics(self, state: HoldupState, inlet_flows: jax.Array, inputs: Mapping[str, jax.Array], params: HoldupParams) -> Hydraulics:
        """Realized draw and overflow flows, including the wet-floor interlock."""
        draws = self._draw_flows(inlet_flows, inputs, state, params)
        return Hydraulics(draws, self._overflow_flow(state, inlet_flows, draws, inputs, params))

    def net_inflow(
        self,
        inlet_flows: jax.Array,
        inputs: Mapping[str, jax.Array],
        state: HoldupState | None = None,
        params: HoldupParams | None = None,
    ) -> jax.Array:
        """Unconstrained net balance b (m³/h): inflow less realized draws, before any overflow."""
        return jnp.sum(inlet_flows) - jnp.sum(self._draw_flows(inlet_flows, inputs, state, params))

    def commanded_net_inflow(
        self,
        inlet_flows: jax.Array,
        inputs: Mapping[str, jax.Array],
        state: HoldupState | None = None,
        params: HoldupParams | None = None,
    ) -> jax.Array:
        """Inflow less commanded and head-driven draws, ignoring wet-floor starving (m³/h)."""
        commanded = sum((inputs[draw_signal(draw)] for draw in self._commanded_draws), jnp.zeros(()))
        law_draws = self._law_draw_flows(state, params)
        return jnp.sum(inlet_flows) - commanded - jnp.sum(law_draws)

    def evaluate_group(
        self, group_name: str, state: HoldupState, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: HoldupParams
    ) -> GroupResult:
        match group_name:
            case "draw_flows":
                inlet_flows = self._read_inlet_flows(reads)
                realized = self._draw_flows(inlet_flows, inputs, state, params)
                return GroupResult(tuple(realized[self.draws.index(draw)] for draw in self._interlocked_draws))
            case "capacity_overflow":
                inlet_flows = self._read_inlet_flows(reads)
                realized = self._draw_flows(inlet_flows, inputs, state, params)
                overflow = self._capacity_flow(inlet_flows, realized, inputs)
                return GroupResult((*(realized[self.draws.index(draw)] for draw in self._stage_draws), overflow))
            case "held_draw_flows":
                return GroupResult(tuple(inputs[draw_signal(draw)] for draw in self.held_draw_laws))
            case "recycle_draw_flows":
                return GroupResult(tuple(inputs[draw_signal(draw)] for draw in self.recycle_draws))
            case "weir_flow":
                return GroupResult((self._weir_flow(state, params),))
            case "composition":
                concentrations = reconstruct(self.chart, state).concentrations
                return GroupResult((concentrations,) * len(self.outlets))
            case "context":
                return self.context.evaluate(self.outlets, inputs)
            case _:
                raise ValueError(f"variable holdup has no group {group_name!r}")

    def derivatives(self, state: HoldupState, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: HoldupParams, outlets: Mapping[str, Stream]) -> HoldupState:
        inventory = reconstruct(self.chart, state)
        inlet_flows = jnp.stack([inlets[name].flow for name in self.inlets])
        draws = jnp.stack([outlets[name].flow for name in self.draws]) if self.draws else jnp.zeros((0,), dtype=inlet_flows.dtype)
        overflow = outlets[self.overflow].flow if self.overflow is not None else jnp.zeros((), dtype=inlet_flows.dtype)

        source_rate = jnp.zeros_like(inventory.concentrations)
        for source in self.sources:
            signals = {signal: inputs[signal] for signal in source.signals}
            source_rate = source.add_to(
                source_rate,
                inventory.concentrations,
                signals,
                inputs[CONTEXT_TEMPERATURE],
                jnp.sum(inlet_flows),
                state.volume_m3,
            )

        load_rate = sum((inputs[load_signal(load)] for load in self.loads), jnp.zeros_like(inventory.amounts))

        balance = inventory_balance(
            self.chart,
            state,
            inventory,
            inlet_flows,
            jnp.stack([inlets[name].components for name in self.inlets]),
            draws,
            overflow,
            source_rate,
            amount_source=load_rate,
        )
        return HoldupState(balance.volume_rate, balance.coordinate_rate)

    def project(self, state: HoldupState, params: HoldupParams) -> HoldupState:
        return state

    @property
    def _draw_inputs(self) -> tuple[str, ...]:
        return (
            *(draw_signal(draw) for draw in self._commanded_draws),
            *((DRAW_INTERLOCK,) if self._interlocked_draws else ()),
        )

    @property
    def _mode_ports(self) -> tuple[str, ...]:
        capacity = (CAPACITY_ACTIVE,) if self.overflow_law is OverflowLaw.CAPACITY else ()
        return (*capacity, *((DRAW_INTERLOCK,) if self._interlocked_draws else ()))

    @property
    def _interlocked_draws(self) -> tuple[str, ...]:
        return tuple(draw for draw in self._stage_draws if draw not in self.recycle_draws)

    @property
    def _stage_draws(self) -> tuple[str, ...]:
        return tuple(draw for draw in self.draws if draw not in self.held_draw_laws)

    @property
    def _commanded_draws(self) -> tuple[str, ...]:
        return tuple(draw for draw in self.draws if draw not in self.draw_laws)

    @property
    def _inlet_flow_fields(self) -> tuple[LocalField, ...]:
        return tuple(LocalField(inlet, StreamField.FLOW) for inlet in self.inlets)

    def _read_inlet_flows(self, reads: Mapping[LocalField, jax.Array]) -> jax.Array:
        return jnp.stack([reads[field] for field in self._inlet_flow_fields]) if self.inlets else jnp.zeros(0)

    def _draw_flows(
        self,
        inlet_flows: jax.Array,
        inputs: Mapping[str, jax.Array],
        state: HoldupState | None = None,
        params: HoldupParams | None = None,
    ) -> jax.Array:
        """Resolve commanded and head-driven draws, applying the existing wet-floor interlock."""
        if not self.draws:
            return jnp.zeros(0)
        commanded = {draw: inputs[draw_signal(draw)] for draw in self._commanded_draws}
        interlocked = jnp.asarray([draw in self._interlocked_draws for draw in self._commanded_draws])
        returned = jnp.asarray([draw in self.recycle_draws for draw in self._commanded_draws])
        commanded_values = jnp.stack(tuple(commanded[draw] for draw in self._commanded_draws)) if commanded else jnp.zeros((0,))
        demand = jnp.sum(jnp.where(interlocked, jnp.maximum(commanded_values, 0.0), 0.0))
        recycle_return = jnp.sum(jnp.where(returned, jnp.maximum(commanded_values, 0.0), 0.0))
        supply = jnp.maximum(jnp.sum(inlet_flows) - recycle_return, 0.0)
        scale = jnp.where(demand > supply, supply / jnp.where(demand > 0.0, demand, 1.0), 1.0)
        active = inputs.get(DRAW_INTERLOCK, jnp.asarray(0)) != 0
        law_flows = self._law_draw_flows(state, params)
        flows: list[jax.Array] = []
        for draw in self.draws:
            if draw in self.draw_laws:
                law_flow = law_flows[self._law_draws.index(draw)]
                flows.append(jnp.where(active, 0.0, law_flow))
            else:
                index = self._commanded_draws.index(draw)
                flow = commanded_values[index]
                if draw in self._interlocked_draws:
                    flow = jnp.where(active, flow * scale, flow)
                flows.append(flow)
        return jnp.stack(flows)

    def _law_draw_flows(self, state: HoldupState | None, params: HoldupParams | None) -> jax.Array:
        if not self._law_draws:
            return jnp.zeros((0,))
        if state is None or params is None:
            raise ValueError("head-driven draws require stage state and HoldupParams")
        head = self._head_m(state, params)
        return jnp.maximum(jnp.stack(
            tuple(
                self.draw_laws[draw].flow_m3_per_s(head, params.draw_law_params[draw]) * SECONDS_PER_HOUR
                for draw in self._law_draws
            )
        ), 0.0)

    def _head_m(self, state: HoldupState, params: HoldupParams) -> jax.Array:
        if params.geometry is None:
            raise ValueError("draw laws require HoldupParams.geometry")
        declared = {*self.draw_laws, *self.held_draw_laws}
        missing = declared.difference(params.draw_law_params)
        extra = set(params.draw_law_params).difference(declared)
        if missing or extra:
            raise ValueError(f"draw law parameters mismatch: missing {sorted(missing)}, extra {sorted(extra)}")
        return jnp.maximum(params.geometry.level_m(jnp.maximum(state.volume_m3, 0.0)), 0.0)

    @property
    def _law_draws(self) -> tuple[str, ...]:
        return tuple(draw for draw in self.draws if draw in self.draw_laws)

    def _overflow_flow(
        self, state: HoldupState, inlet_flows: jax.Array, draws: jax.Array, inputs: Mapping[str, jax.Array], params: HoldupParams
    ) -> jax.Array:
        if self.overflow is None:
            return jnp.zeros(())
        if self.overflow_law is OverflowLaw.CAPACITY:
            return self._capacity_flow(inlet_flows, draws, inputs)
        return self._weir_flow(state, params)

    def _weir_flow(self, state: HoldupState, params: HoldupParams) -> jax.Array:
        if params.geometry is None or params.weir is None:
            raise ValueError(
                "HoldupParams.geometry and HoldupParams.weir are required when VariableHoldup.overflow_law is WEIR"
            )
        return weir_overflow_m3_per_s(state.volume_m3, params.geometry, params.weir) * SECONDS_PER_HOUR

    def _capacity_flow(self, inlet_flows: jax.Array, draws: jax.Array, inputs: Mapping[str, jax.Array]) -> jax.Array:
        """At the boundary Q_overflow = max(b, 0), so V_dot = min(b, 0); below it nothing spills."""
        net = jnp.sum(inlet_flows) - jnp.sum(draws)
        return jnp.where(inputs[CAPACITY_ACTIVE] != 0, jnp.maximum(net, 0.0), 0.0)


@dataclass(frozen=True)
class HoldupTolerance:
    """Event tolerances in physical units: time (h), volume (m³), net flow (m³/h) and chart invariant amount."""

    time_h: float = 1e-9
    volume_m3: float = 1e-9
    flow_m3_per_h: float = 1e-9
    amount: float = 1e-9


DEFAULT_TOLERANCE = HoldupTolerance()
HOLDUP_CHECKS = ("positive_volume", "reconstructable", "wet_volume")


def holdup_policy(
    unit: VariableHoldup,
    tolerance: HoldupTolerance = DEFAULT_TOLERANCE,
    nonnegative_channels: tuple[str, ...] = (),
) -> IntegrationPolicy[HoldupState, HoldupParams]:
    """The holdup's wet-domain checks, boundary modes and events.

    Volume and coordinates must be finite, the volume positive and the chart reconstructable within its
    roundoff tolerance; those are hard limits evaluated before any division. `V >= V_min` (admissible at
    equality) bounds the wet domain: it is a continuation check, located by the wet-level event, which
    proportionally caps service draws to positive inlet flow excluding returned recycle until the commanded
    net inflow turns positive again. Negative inlet flows are not capped; their source must enforce any wet-floor
    limit it requires. A
    capacity law enters its boundary mode when `V_c - V` falls through zero and leaves it when the net
    inflow turns negative. Named nonnegative channels are hard stage checks, so a crossing trial is retried
    at a shorter interval. A fast chart segments trials where its signed invariant `I` changes sign.
    """
    modes = unit.mode_ports
    volume = EventTolerance(tolerance.time_h, tolerance.volume_m3)
    coordinate_indices = []
    for channel in nonnegative_channels:
        channel_index = unit.schema.names.index(channel)
        if isinstance(unit.chart, FastReactionClosure):
            coordinate_indices.append(unit.chart.untouched.index(channel_index))
        elif isinstance(unit.chart, IdentityChart):
            coordinate_indices.append(channel_index)
        else:
            raise ValueError(f"chart {type(unit.chart).__name__} cannot check individual inventory channels")

    def check_domain_state(state: HoldupState, inputs: Mapping[str, jax.Array], params: HoldupParams, current: Modes) -> CheckResult:
        v = state.volume_m3
        nonnegative = tuple(~(state.amount_coordinates[index] >= 0.0) for index in coordinate_indices)
        return check_result((~(v > 0), ~unit.chart.reconstructable(state.amount_coordinates), ~(v >= params.v_min_m3), *nonnegative))

    def witness(state: HoldupState, params: HoldupParams) -> HoldupState:
        return HoldupState(jnp.full_like(state.volume_m3, params.v_min_m3), jnp.zeros_like(state.amount_coordinates))

    def wet_margin(state: HoldupState, params: HoldupParams, current: Modes, inputs: Modes, fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        return state.volume_m3 - params.v_min_m3

    events: list[EventSpec[HoldupState, HoldupParams]] = []
    if unit.overflow_law is OverflowLaw.CAPACITY:
        events += _capacity_events(unit, tolerance)
    if unit._interlocked_draws:
        inflows = tuple(LocalField(inlet, StreamField.FLOW) for inlet in unit.inlets)

        def commanded_net_inflow(
            state: HoldupState, params: HoldupParams, current: Modes, inputs: Modes, fields: Mapping[LocalField, jax.Array]
        ) -> jax.Array:
            inlet_flows = jnp.stack([fields[read] for read in inflows])
            net_inflow = unit.commanded_net_inflow(inlet_flows, inputs, state, params)
            supply = jnp.maximum(jnp.sum(inlet_flows), 0.0)
            # The 0.1% release margin is below flow-instrument resolution.
            return net_inflow - params.release_fraction * supply

        events += [
            EventSpec("wet_interlock", wet_margin, "m3", CrossingDirection.DOWN, _mode_is(DRAW_INTERLOCK, 0), volume, _set(DRAW_INTERLOCK, 1), (DRAW_INTERLOCK,)),
            EventSpec(
                "wet_release",
                commanded_net_inflow,
                "m3/h",
                CrossingDirection.UP,
                _mode_is(DRAW_INTERLOCK, 1),
                EventTolerance(tolerance.time_h, tolerance.flow_m3_per_h),
                _set(DRAW_INTERLOCK, 0),
                (DRAW_INTERLOCK,),
                stage_reads=inflows,
            ),
        ]
    if isinstance(unit.chart, FastReactionClosure):
        events.append(_branch_event(unit.chart, tolerance))

    checks = (*HOLDUP_CHECKS, *(f"nonnegative_{name}" for name in nonnegative_channels))
    return IntegrationPolicy(checks, check_domain_state, modes=modes, finite_state=True, events=tuple(events), continuation=("wet_volume",), witness=witness)


def _capacity_events(unit: VariableHoldup, tolerance: HoldupTolerance) -> list[EventSpec[HoldupState, HoldupParams]]:
    inflows = tuple(LocalField(inlet, StreamField.FLOW) for inlet in unit.inlets)

    def headroom(state: HoldupState, params: HoldupParams, current: Modes, inputs: Modes, fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        if params.capacity_m3 is None:
            raise ValueError("HoldupParams.capacity_m3 is required for a fixed-capacity VariableHoldup")
        return params.capacity_m3 - state.volume_m3

    def net_inflow(state: HoldupState, params: HoldupParams, current: Modes, inputs: Modes, fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        return unit.net_inflow(jnp.stack([fields[read] for read in inflows]), inputs, state, params)

    return [
        EventSpec(
            "capacity_entry",
            headroom,
            "m3",
            CrossingDirection.DOWN,
            _mode_is(CAPACITY_ACTIVE, 0),
            EventTolerance(tolerance.time_h, tolerance.volume_m3),
            _set(CAPACITY_ACTIVE, 1),
            (CAPACITY_ACTIVE,),
        ),
        EventSpec(
            "capacity_release",
            net_inflow,
            "m3/h",
            CrossingDirection.DOWN,
            _mode_is(CAPACITY_ACTIVE, 1),
            EventTolerance(tolerance.time_h, tolerance.flow_m3_per_h),
            _set(CAPACITY_ACTIVE, 0),
            (CAPACITY_ACTIVE,),
            stage_reads=inflows,
        ),
    ]


def _branch_event(chart: FastReactionClosure, tolerance: HoldupTolerance) -> EventSpec[HoldupState, HoldupParams]:
    index = len(chart.untouched)

    def invariant(state: HoldupState, params: HoldupParams, current: Modes, inputs: Modes, fields: Mapping[LocalField, jax.Array]) -> jax.Array:
        return state.amount_coordinates[index]

    return EventSpec("fast_branch", invariant, "amount", CrossingDirection.BOTH, _always, EventTolerance(tolerance.time_h, tolerance.amount), _no_change, ())


def _mode_is(mode: str, value: int) -> Callable[[Modes], jax.Array]:
    def active(current: Modes) -> jax.Array:
        return current[mode] == value

    return active


def _set(mode: str, value: int) -> Callable[[Modes], Modes]:
    def transition(current: Modes) -> Modes:
        return {mode: jnp.asarray(value)}

    return transition


def _always(current: Modes) -> jax.Array:
    return jnp.ones((), bool)


def _no_change(current: Modes) -> Modes:
    return {}

CITATION_EXCEPTION: str = (
    'Implements variable-volume well-mixed conservation with prescribed draw and '
    'overflow policies; no empirical weir correlation or kinetic parameter is fitted '
    'in this module.'
)
