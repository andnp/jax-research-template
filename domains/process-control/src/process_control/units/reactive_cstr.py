from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentSchema
from process_control.fields import ConstantContext, EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.kinetics import ZERO_CELSIUS
from process_control.streams import Stream

FEED_FLOW = LocalField("in", StreamField.FLOW)


class Source(Protocol):
    """Add rates using the inlet flow and current liquid volume in m³.

    Rates are per unit volume; extensive reagent inputs use `flow_m3_per_h` and `volume_m3`.
    """

    @property
    def schema(self) -> ComponentSchema: ...

    @property
    def signals(self) -> tuple[str, ...]: ...

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]: ...

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ) -> jax.Array: ...


@runtime_checkable
class ParameterizedSource(Source, Protocol):
    @property
    def parameter_names(self) -> tuple[str, ...]: ...


def unchanged(state: jax.Array):
    return state


def nonnegative(state: jax.Array):
    return jnp.maximum(state, 0.0)


@jax_dataclass
class ReactiveCSTRParams:
    """Reactor volume, fallback temperature, and mutable named parameters read by bound sources."""

    volume: float
    temperature: float = 15.0
    source_params: Mapping[str, jax.Array] = field(default_factory=dict)


@dataclass(frozen=True)
class ReactiveCSTR:
    """Constant-volume CSTR whose composition changes by dilution plus the rates of its bound sources.

    Every source is evaluated on the same state and their rates add. The outlet passes the inlet flow
    through and carries the reactor state as its composition. Inputs are the sources' declared signals
    and, when `temperature_input` is set, `temperature` (°C), passed to sources in K. `projection` maps
    each integration substep's state onto the states the plant admits; it changes nothing by default.
    The outlet leaves at the prescribed `context`, whose temperature signal is separate from the
    biological `temperature` input.
    """

    schema: ComponentSchema
    sources: tuple[Source, ...] = ()
    temperature_input: bool = True
    projection: Callable[[jax.Array], jax.Array] = unchanged
    context: PrescribedContext | ConstantContext = field(kw_only=True)

    def __post_init__(self) -> None:
        for source in self.sources:
            if source.schema != self.schema:
                raise ValueError(f"a source bound to {source.schema.names} cannot act on a reactor carrying {self.schema.names}")
        source_parameters = tuple(
            name for source in self.sources if isinstance(source, ParameterizedSource) for name in source.parameter_names
        )
        if len(source_parameters) != len(set(source_parameters)):
            raise ValueError(f"source parameter names must be unique, got {source_parameters}")
        source_signals = {name for source in self.sources for name in source.signals}
        if source_signals & set(source_parameters):
            raise ValueError("source parameter names must not overlap routed input signals")

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"in": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=(LocalField("out", StreamField.FLOW),), reads=(FEED_FLOW,)),
            EvaluationGroup("composition", outputs=(LocalField("out", StreamField.COMPONENTS),), reads=(), reads_state=True),
            self.context.group(("out",)),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        signals = tuple(dict.fromkeys(signal for source in self.sources for signal in source.signals))
        temperature = ("temperature",) if self.temperature_input else ()
        return tuple(dict.fromkeys((*signals, *temperature, *self.context.input_signals)))

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        fields: dict[str, InputFieldSpec] = {}
        if self.temperature_input:
            fields["temperature"] = InputFieldSpec((), "degC")
        for name in self.context.input_signals:
            fields.setdefault(name, InputFieldSpec((), "K"))
        for source in self.sources:
            for name, spec in source.signal_fields.items():
                if name in fields and fields[name] != spec:
                    raise ValueError(f"source signal {name!r} has conflicting input field units")
                fields[name] = spec
        return fields

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self, group_name: str, state: jax.Array, reads: Mapping[LocalField, jax.Array], inputs: Mapping[str, jax.Array], params: ReactiveCSTRParams
    ) -> GroupResult:
        match group_name:
            case "flow":
                return GroupResult((reads[FEED_FLOW],))
            case "composition":
                return GroupResult((state,))
            case "context":
                return self.context.evaluate(("out",), inputs)
            case _:
                raise ValueError(f"reactive CSTR has no group {group_name!r}")

    def derivatives(self, state: jax.Array, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: ReactiveCSTRParams, outlets: Mapping[str, Stream]) -> jax.Array:
        feed = inlets["in"]
        temperature = inputs["temperature"] if self.temperature_input else jnp.asarray(params.temperature)
        temperature_k = temperature + ZERO_CELSIUS

        sources = jnp.zeros_like(state)
        for source in self.sources:
            parameter_names = source.parameter_names if isinstance(source, ParameterizedSource) else ()
            source_inputs = {name: inputs[name] for name in source.signals} | {
                name: params.source_params[name] for name in parameter_names
            }
            sources = source.add_to(
                sources,
                state,
                source_inputs,
                temperature_k,
                feed.flow,
                jnp.asarray(params.volume),
            )
        return feed.flow / params.volume * (feed.components - state) + sources

    def project(self, state: jax.Array, params: ReactiveCSTRParams) -> jax.Array:
        return self.projection(state)

CITATION_EXCEPTION: str = 'Adds generic source rates to a well-mixed reactor inventory; reaction kinetics and stoichiometry are supplied by bound source components.'
