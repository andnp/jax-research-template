
"""Instant chlorine demand at the dose point and bulk decay in contact basins."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.drinking_water_quality import chlorine_demand
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.streams import Stream
from process_control.units.chlorine_demand import CHLORINE_BULK_DECAY_RATE

FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)
CHLORINE_DOSE_INPUT = "chlorine_dose"


@jax_dataclass
class ChlorineDoseTreatmentParams:
    demand_per_tss: float = 0.02
    demand_per_doc: float = 0.4


@dataclass(frozen=True)
class ChlorineDoseTreatment:
    schema: ComponentSchema
    context: PrescribedContext

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return {"out": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup(
                "dose",
                outputs=(LocalField("out", StreamField.FLOW), LocalField("out", StreamField.COMPONENTS)),
                reads=(FEED_FLOW, FEED_COMPONENTS),
                input_names=(CHLORINE_DOSE_INPUT,),
            ),
            self.context.group(("out",)),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (CHLORINE_DOSE_INPUT, *self.context.input_signals)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            CHLORINE_DOSE_INPUT: InputFieldSpec((), "mg/L as Cl2"),
            **{name: InputFieldSpec((), "K") for name in self.context.input_signals},
        }

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self,
        group_name: str,
        state: None,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: ChlorineDoseTreatmentParams,
    ) -> GroupResult:
        del state
        match group_name:
            case "dose":
                components = reads[FEED_COMPONENTS]
                demand = chlorine_demand(
                    components[self.schema.index("tss")],
                    components[self.schema.index("doc")],
                    params.demand_per_tss,
                    params.demand_per_doc,
                )
                residual = jnp.maximum(inputs[CHLORINE_DOSE_INPUT] - demand, 0.0)
                treated = components.at[self.schema.index("free_chlorine")].set(residual)
                return GroupResult((reads[FEED_FLOW], treated))
            case "context":
                return self.context.evaluate(("out",), inputs)
            case _:
                raise ValueError(f"chlorine dose unit has no group {group_name!r}")

    def derivatives(
        self,
        state: None,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: ChlorineDoseTreatmentParams,
        outlets: Mapping[str, Stream],
    ) -> None:
        del state, inlets, inputs, params
        return None

    def project(self, state: None, params: ChlorineDoseTreatmentParams) -> None:
        del params
        return None


@dataclass(frozen=True)
class ChlorineBulkDecaySource:
    schema: ComponentSchema

    @property
    def signals(self) -> tuple[str, ...]:
        return ()

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {}

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return (CHLORINE_BULK_DECAY_RATE,)

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ) -> jax.Array:
        del temperature_k, flow_m3_per_h, volume_m3
        chlorine_index = self.schema.index("free_chlorine")
        decay_rate = signals[CHLORINE_BULK_DECAY_RATE]
        return total.at[..., chlorine_index].add(-decay_rate * state[..., chlorine_index])


jax.tree_util.register_dataclass(
    ChlorineBulkDecaySource,
    data_fields=[],
    meta_fields=["schema"],
)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=("Powell et al.",),
        year=2000,
        title="Factors which control bulk chlorine decay rates",
        venue="Water Research",
        doi="10.1016/S0043-1354(99)00097-4",
        note="First-order bulk chlorine decay used after instantaneous dose demand.",
    ),
)
