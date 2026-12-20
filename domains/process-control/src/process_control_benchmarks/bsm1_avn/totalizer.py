from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, StreamField
from process_control.streams import Stream
from process_control.units.exchange import DissolvedGasExchange, DissolvedGasExchangeParams


@jax_dataclass
class GasFluxState:
    stripped_n2o_n_kg: jax.Array


@dataclass(frozen=True)
class GasFluxCounter:
    schema: ComponentSchema
    exchange: DissolvedGasExchange
    params: DissolvedGasExchangeParams
    component_index: int
    reactor_volume_m3: float

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"in": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return tuple(
            EvaluationGroup(
                f"forward_{field.value}",
                outputs=(LocalField("out", field),),
                reads=(LocalField("in", field),),
            )
            for field in StreamField
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("kla", "temperature_k")

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {"kla": InputFieldSpec((), "h-1"), "temperature_k": InputFieldSpec((), "K")}

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self,
        group_name: str,
        state: GasFluxState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, inputs, params
        field = next(field for field in StreamField if f"forward_{field.value}" == group_name)
        return GroupResult((reads[LocalField("in", field)],))

    def derivatives(
        self,
        state: GasFluxState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: None,
        outlets: Mapping[str, Stream],
    ) -> GasFluxState:
        del state, params
        concentration = inlets["in"].components[self.component_index]
        rate = self.exchange.rates(
            jnp.asarray((concentration,)),
            {"kla": inputs["kla"]},
            inputs["temperature_k"],
            self.params,
        )[0]
        return GasFluxState(jnp.maximum(-rate, 0.0) * self.reactor_volume_m3 / 1000.0)

    def project(self, state: GasFluxState, params: None) -> GasFluxState:
        del params
        return state


@jax_dataclass
class AvNAccountingState:
    carbon_volume_m3: jax.Array
    influent_n_kg: jax.Array


@dataclass(frozen=True)
class AvNAccounting:
    """Accumulate carbon use and influent nitrogen from declared interval rates."""

    schema: ComponentSchema

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        spec = PortSpec(self.schema, Phase.LIQUID)
        return {"effluent": spec, "waste": spec}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        spec = PortSpec(self.schema, Phase.LIQUID)
        return {"out_effluent": spec, "out_waste": spec}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return tuple(
            EvaluationGroup(
                f"forward_{field.value}",
                outputs=tuple(LocalField(outlet, field) for outlet in ("out_effluent", "out_waste")),
                reads=tuple(LocalField(inlet, field) for inlet in ("effluent", "waste")),
            )
            for field in StreamField
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("carbon_flow", "influent_n_rate")

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {"carbon_flow": InputFieldSpec((), "m3/h"), "influent_n_rate": InputFieldSpec((), "kg N/h")}

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self,
        group_name: str,
        state: AvNAccountingState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, inputs, params
        field = next(field for field in StreamField if f"forward_{field.value}" == group_name)
        return GroupResult((reads[LocalField("effluent", field)], reads[LocalField("waste", field)]))

    def derivatives(
        self,
        state: AvNAccountingState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: None,
        outlets: Mapping[str, Stream],
    ) -> AvNAccountingState:
        del state, inlets, params
        return AvNAccountingState(inputs["carbon_flow"], inputs["influent_n_rate"])

    def project(self, state: AvNAccountingState, params: None) -> AvNAccountingState:
        del params
        return state
