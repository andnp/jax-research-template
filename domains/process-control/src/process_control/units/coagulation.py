"""Stream-balanced drinking-water coagulation unit."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax

from process_control._jax_dataclass import jax_dataclass
from process_control.chemistry.coagulation import CoagulationParams
from process_control.chemistry.drinking_water_quality import coagulate_tss, permeate_doc
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.streams import Stream

FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)
TURBIDITY_INPUT = "turbidity"
COAGULANT_DOSE_INPUT = "coagulant_dose"


@jax_dataclass
class CoagulationUnitParams:
    """Numerical configuration for the stream coagulation response."""

    dose_opt_base: float = 30.0
    eta_max: float = 0.90
    alpha: float = 2.0
    turbidity_sensitivity: float = 0.5
    ref_turbidity: float = 10.0
    min_removal: float = 0.05
    tss_per_turbidity: float = 2.5
    mean_turbidity: float = 10.0
    raw_doc: float = 4.0
    doc_per_ntu: float = 0.25
    doc_removal_max: float = 0.4
    doc_removal_half_dose: float = 15.0

    def chemistry(self) -> CoagulationParams:
        return CoagulationParams(
            dose_opt_base=self.dose_opt_base,
            eta_max=self.eta_max,
            alpha=self.alpha,
            turbidity_sensitivity=self.turbidity_sensitivity,
            ref_turbidity=self.ref_turbidity,
            min_removal=self.min_removal,
        )


def drinking_water_schema() -> ComponentSchema:
    """Schema for drinking-water quality through membrane disinfection."""
    return ComponentSchema(
        names=("tss", "doc", "free_chlorine"),
        particulate=(True, False, False),
        tss_factor=(1.0, 0.0, 0.0),
        bases=(
            ComponentBasis("g/m3", Quantity.PROXY, "TSS"),
            ComponentBasis("mg/L", Quantity.PROXY, "DOC"),
            ComponentBasis("mg/L as Cl2", Quantity.PROXY, "Cl2"),
        ),
    )


@dataclass(frozen=True)
class CoagulationUnit:
    """Apply the shared drinking-water coagulation response to a liquid stream."""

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
                "coagulation",
                outputs=(LocalField("out", StreamField.FLOW), LocalField("out", StreamField.COMPONENTS)),
                reads=(FEED_FLOW, FEED_COMPONENTS),
                input_names=(TURBIDITY_INPUT, COAGULANT_DOSE_INPUT),
            ),
            self.context.group(("out",)),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (TURBIDITY_INPUT, COAGULANT_DOSE_INPUT, *self.context.input_signals)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            TURBIDITY_INPUT: InputFieldSpec((), "NTU"),
            COAGULANT_DOSE_INPUT: InputFieldSpec((), "mg/L"),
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
        params: CoagulationUnitParams,
    ) -> GroupResult:
        del state
        match group_name:
            case "coagulation":
                feed_components = reads[FEED_COMPONENTS]
                feed_tss = feed_components[self.schema.index("tss")]
                feed_doc = feed_components[self.schema.index("doc")]
                turbidity = inputs[TURBIDITY_INPUT]
                dose = inputs[COAGULANT_DOSE_INPUT]
                chemistry = params.chemistry()
                post_tss, _ = coagulate_tss(feed_tss, turbidity, dose, chemistry)
                post_doc = permeate_doc(
                    turbidity,
                    params.mean_turbidity,
                    feed_doc,
                    params.doc_per_ntu,
                    dose,
                    params.doc_removal_max,
                    params.doc_removal_half_dose,
                )
                components = feed_components.at[self.schema.index("tss")].set(post_tss)
                components = components.at[self.schema.index("doc")].set(post_doc)
                return GroupResult((reads[FEED_FLOW], components))
            case "context":
                return self.context.evaluate(("out",), inputs)
            case _:
                raise ValueError(f"coagulation unit has no group {group_name!r}")

    def derivatives(self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: CoagulationUnitParams, outlets: Mapping[str, Stream]) -> None:
        del state, inlets, inputs, params
        return None

    def project(self, state: None, params: CoagulationUnitParams) -> None:
        del params
        return None

CITATION_EXCEPTION: str = 'Adapts the shared chemistry.coagulation response to stream ports; the dose-response model and its source are recorded in that chemistry module.'
