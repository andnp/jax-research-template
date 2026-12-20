"""Reduced-order belt-press solids separation for synthetic sludge benchmarks."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, PrescribedContext, StreamField
from process_control.rate_laws.andrews import andrews
from process_control.rate_laws.monod import monod
from process_control.streams import Stream

FEED_FLOW = LocalField("feed", StreamField.FLOW)
FEED_COMPONENTS = LocalField("feed", StreamField.COMPONENTS)
PRESS_SIGNALS = ("polymer_dose", "belt_flow", "polymer_demand")
OUTLETS = ("cake", "filtrate", "bypass")


@jax_dataclass
class DewateringParams:
    max_throughput: float = 50.0
    base_capture: float = 0.85
    # Kholisa et al. report polymer-, flow-, and belt-speed-dependent capture; this synthetic maximum is assumed.
    max_capture: float = 0.97
    # Practice range described in WEF MOP 8; not calibrated to the cited experimental plant.
    k_polymer_capture: float = 3.0
    # Reduced-order overdose inhibition; numeric value is not sludge-calibrated.
    ki_polymer_capture: float = 30.0
    base_dryness: float = 0.18
    max_dryness: float = 0.30
    k_polymer_dryness: float = 4.0
    speed_penalty: float = 0.15
    dryness_speed_penalty: float = 0.05


@dataclass(frozen=True)
class DewateringPress:
    """Separate sludge into cake and filtrate using an assumed reduced-order response.

    Kholisa, Fester and Haldenwang, “Prediction of filtrate suspended solids and solids capture based on
    operating parameters for belt filter press,” Chemical Engineering Research and Design 134 (2018),
    268–276, DOI 10.1016/j.cherd.2018.04.005, motivates dependence on polymer dose, feed flow, and belt speed.
    The equations and constants here are synthetic assumptions, not that paper's fitted response surface.
    """

    schema: ComponentSchema
    context: PrescribedContext

    def __post_init__(self) -> None:
        if len(self.schema.names) != 1:
            raise ValueError("dewatering press requires one total-solids component")

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"feed": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        return dict.fromkeys(OUTLETS, PortSpec(self.schema, Phase.LIQUID))

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return (
            EvaluationGroup(
                "separation",
                outputs=tuple(LocalField(name, field) for name in OUTLETS for field in (StreamField.FLOW, StreamField.COMPONENTS)),
                reads=(FEED_FLOW, FEED_COMPONENTS),
                input_names=PRESS_SIGNALS,
            ),
            self.context.group(OUTLETS),
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (*PRESS_SIGNALS, *self.context.input_signals)

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            "polymer_dose": InputFieldSpec((), "mg/L"),
            "belt_flow": InputFieldSpec((), "m3/h"),
            "polymer_demand": InputFieldSpec((), "dimensionless"),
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
        params: DewateringParams,
    ) -> GroupResult:
        del state
        match group_name:
            case "separation":
                result = _press_result(reads[FEED_COMPONENTS][0], reads[FEED_FLOW], inputs, params)
                return GroupResult((
                    result.cake_flow,
                    jnp.atleast_1d(result.cake_tss),
                    result.filtrate_flow,
                    jnp.atleast_1d(result.filtrate_tss),
                    result.bypass_flow,
                    jnp.atleast_1d(reads[FEED_COMPONENTS][0]),
                ))
            case "context":
                return self.context.evaluate(OUTLETS, inputs)
            case _:
                raise ValueError(f"dewatering press has no group {group_name!r}")

    def derivatives(self, state: None, inlets: Mapping[str, Stream], inputs: Mapping[str, jax.Array], params: DewateringParams, outlets: Mapping[str, Stream]) -> None:
        del state, inlets, inputs, params
        return None

    def project(self, state: None, params: DewateringParams) -> None:
        del params
        return None


class PressOutputs(NamedTuple):
    cake_flow: jax.Array
    filtrate_flow: jax.Array
    bypass_flow: jax.Array
    cake_tss: jax.Array
    filtrate_tss: jax.Array


def _press_result(
    feed_tss: jax.Array,
    q_feed: jax.Array,
    inputs: Mapping[str, jax.Array],
    params: DewateringParams,
) -> PressOutputs:
    polymer_dose = inputs["polymer_dose"] / jnp.maximum(inputs["polymer_demand"], 1e-10)
    belt_flow = jnp.maximum(inputs["belt_flow"], 0.0)
    belt_speed = jnp.clip(belt_flow / params.max_throughput, 0.0, 1.0)
    q_actual = jnp.minimum(q_feed, belt_flow)
    # Polymer dose and feed TSS both describe concentrations, so their ratio is independent of flow.
    # The factor of 1000 converts the dose-to-solids mass ratio to kg polymer per tonne dry solids.
    dose_ratio = 1000.0 * polymer_dose / (feed_tss + 1e-10)
    peak_ratio = jnp.sqrt(params.k_polymer_capture * params.ki_polymer_capture)
    peak = andrews(peak_ratio, params.k_polymer_capture, params.ki_polymer_capture)
    response = andrews(dose_ratio, params.k_polymer_capture, params.ki_polymer_capture)
    # Normalising by the Andrews peak makes max_capture the actual maximum of the response curve.
    capture = params.base_capture + (params.max_capture - params.base_capture) * response / peak
    dryness = params.base_dryness + (params.max_dryness - params.base_dryness) * monod(dose_ratio, params.k_polymer_dryness)
    speed_excess = jnp.maximum(belt_speed - 0.5, 0.0)
    capture = jnp.clip(capture - params.speed_penalty * speed_excess, 0.0, 1.0)
    dryness = jnp.clip(dryness - params.dryness_speed_penalty * speed_excess, 0.0, params.max_dryness)
    # Captured solids mass flow divided by cake solids concentration gives cake volume flow.
    cake_flow = q_actual * feed_tss * capture / (dryness * 1e6 + 1e-10)
    filtrate_flow = jnp.maximum(q_actual - cake_flow, 0.0)
    cake_tss = dryness * 1e6
    filtrate_tss = jnp.where(
        filtrate_flow > 0.0,
        feed_tss * q_actual * (1.0 - capture) / (filtrate_flow + 1e-10),
        0.0,
    )
    cake_flow = jnp.where(q_actual > 1e-6, cake_flow, 0.0)
    cake_tss = jnp.where(q_actual > 1e-6, cake_tss, 0.0)
    return PressOutputs(cake_flow, filtrate_flow, q_feed - q_actual, cake_tss, filtrate_tss)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('N. Kholisa', 'V. Fester', 'R. Haldenwang'),
        year=2018,
        title='Prediction of filtrate suspended solids and solids capture based on operating parameters for belt filter press',
        venue='Chemical Engineering Research and Design',
        doi='10.1016/j.cherd.2018.04.005',
        note='Qualitative dependence on polymer dose, feed flow and belt speed; implementation coefficients and overdose response are synthetic benchmark choices.',
    ),
    Citation(
        authors=('Water Environment Federation',),
        year=2009,
        title='Design of Municipal Wastewater Treatment Plants, Manual of Practice No. 8, 5th ed.',
        venue='WEF Press',
        note='Practice-range context for polymer capture response; not calibration data.',
    ),
)
