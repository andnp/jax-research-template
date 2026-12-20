"""Stateless ideal solids separation for reduced-order activated-sludge benchmarks."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.streams import Stream

FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)
OUTLETS = ("effluent", "return_sludge", "waste_sludge")


def underflow_components(schema: ComponentSchema, components: jax.Array, feed_flow: jax.Array, q_ras: jax.Array, q_waste: jax.Array) -> jax.Array:
    factor = feed_flow / jnp.maximum(q_ras + q_waste, 1.0)
    return jnp.where(schema.particulate_mask, components * factor, components)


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
                reads=(FEED_FLOW, FEED_COMPONENTS),
                input_names=("q_ras", "q_waste"),
            ),
            self.context.group(OUTLETS),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return ("q_ras", "q_waste", "temperature_k")

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            "q_ras": InputFieldSpec((), "m3/h"),
            "q_waste": InputFieldSpec((), "m3/h"),
            "temperature_k": InputFieldSpec((), "K"),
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
        params: None,
    ) -> GroupResult:
        match group_name:
            case "flow":
                q_ras, q_waste = jnp.maximum(inputs["q_ras"], 0.0), jnp.maximum(inputs["q_waste"], 0.0)
                effluent = jnp.maximum(reads[FEED_FLOW] - q_ras - q_waste, 0.0)
                return GroupResult((effluent, q_ras, q_waste))
            case "composition":
                feed = reads[FEED_COMPONENTS]
                particulate = self.schema.particulate_mask
                effluent = jnp.where(particulate, 0.0, feed)
                underflow = underflow_components(self.schema, feed, reads[FEED_FLOW], inputs["q_ras"], inputs["q_waste"])
                return GroupResult((effluent, underflow, underflow))
            case "context":
                return self.context.evaluate(OUTLETS, inputs)
            case _:
                raise ValueError(f"ideal clarifier has no group {group_name!r}")

    def derivatives(self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: None, outlets: Mapping[str, Stream]) -> None:
        return None

    def project(self, state: None, params: None) -> None:
        return None

CITATION_EXCEPTION: str = 'Implements the synthetic benchmark ideal-solids split; it intentionally has no settling velocity, capture correlation or fitted plant parameter.'
