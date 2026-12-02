"""Stateless ideal solids separation for reduced-order activated-sludge benchmarks."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.streams import Stream

FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)
OUTLETS = ("effluent", "return_sludge", "waste_sludge")


@dataclass(frozen=True)
class IdealClarifier:
    schema: ComponentSchema
    context: PrescribedContext

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(OUTLETS, PortSpec(self.schema, Phase.LIQUID))

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup("flow", outputs=tuple(LocalField(name, StreamField.FLOW) for name in OUTLETS), reads=(FEED_FLOW,), input_names=("q_ras", "q_waste")),
            EvaluationGroup(
                "composition",
                outputs=tuple(LocalField(name, StreamField.COMPONENTS) for name in OUTLETS),
                reads=(FEED_COMPONENTS,),
                input_names=("q_ras", "q_waste"),
            ),
            self.context.group(OUTLETS),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("q_ras", "q_waste", "temperature_k", "pressure_pa")

    @property
    def stateful(self) -> bool:
        return False

    def evaluate_group(
        self,
        group_name: str,
        state: None,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        match group_name:
            case "flow":
                q_ras, q_waste = jnp.maximum(inputs["q_ras"], 0.0), jnp.maximum(inputs["q_waste"], 0.0)
                effluent = jnp.maximum(reads[FEED_FLOW] - q_ras - q_waste, 0.0)
                return GroupResult((effluent, q_ras, q_waste))
            case "composition":
                feed = reads[FEED_COMPONENTS]
                factor = reads[FEED_FLOW] / jnp.maximum(inputs["q_ras"] + inputs["q_waste"], 1.0)
                particulate = self.schema.particulate_mask
                effluent = jnp.where(particulate, 0.0, feed)
                underflow = jnp.where(particulate, feed * factor, feed)
                return GroupResult((effluent, underflow, underflow))
            case "context":
                return self.context.evaluate(OUTLETS, inputs)
        raise ValueError(f"ideal clarifier has no group {group_name!r}")

    def derivatives(self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None) -> None:
        return None

    def project(self, state: None, params: None) -> None:
        return None
