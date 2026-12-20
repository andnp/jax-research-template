"""Accepted-step BSM1 performance accumulators carried beside the effluent stream."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentSchema
from process_control.fields import EvaluationGroup, GroupResult, InputFieldSpec, LocalField, Phase, PortSpec, StreamField
from process_control.plants.biology import BIOLOGY_QUALITIES
from process_control.streams import Stream


@jax_dataclass
class BSM1TotalizerState:
    effluent_flow_m3: jax.Array
    effluent_load_g: jax.Array
    effluent_quality_kg: jax.Array
    aeration_kwh: jax.Array
    pumping_kwh: jax.Array
    mixing_kwh: jax.Array
    waste_solids_kg: jax.Array
    limit_violation_h: jax.Array
    kla_h: jax.Array
    q_a_m3: jax.Array
    q_r_m3: jax.Array
    q_w_m3: jax.Array
    influent_flow_m3: jax.Array
    temperature_h: jax.Array


class BSM1Totalizer:
    """Forward effluent and waste unchanged while integrating BSM1 rates at every RK stage."""

    def __init__(self, schema: ComponentSchema, composition: jax.Array, volumes: tuple[float, ...]):
        self.schema = schema
        self.composition = composition
        self.volumes = jnp.asarray(volumes)

    @property
    def inlet_ports(self) -> Mapping[str, PortSpec]:
        return {"effluent": PortSpec(self.schema, Phase.LIQUID), "waste": PortSpec(self.schema, Phase.LIQUID)}

    @property
    def outlet_ports(self) -> Mapping[str, PortSpec]:
        spec = PortSpec(self.schema, Phase.LIQUID)
        return {"out_effluent": spec, "out_waste": spec}

    @property
    def evaluation_groups(self) -> tuple[EvaluationGroup, ...]:
        return tuple(
            EvaluationGroup(
                f"forward_{field.value}",
                outputs=(LocalField("out_effluent", field), LocalField("out_waste", field)),
                reads=(LocalField("effluent", field), LocalField("waste", field)),
            )
            for field in StreamField
        )

    @property
    def input_ports(self) -> tuple[str, ...]:
        return (*tuple(f"kla_{index}" for index in range(1, 6)), "q_a", "q_r", "q_w", "influent_flow", "temperature")

    @property
    def input_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            **{f"kla_{index}": InputFieldSpec((), "h-1") for index in range(1, 6)},
            "q_a": InputFieldSpec((), "m3/h"),
            "q_r": InputFieldSpec((), "m3/h"),
            "q_w": InputFieldSpec((), "m3/h"),
            "influent_flow": InputFieldSpec((), "m3/h"),
            "temperature": InputFieldSpec((), "degC"),
        }

    @property
    def stateful(self) -> bool:
        return True

    def evaluate_group(
        self,
        group_name: str,
        state: BSM1TotalizerState,
        reads: Mapping[LocalField, jax.Array],
        inputs: Mapping[str, jax.Array],
        params: None,
    ) -> GroupResult:
        del state, inputs, params
        field = next(field for field in StreamField if f"forward_{field.value}" == group_name)
        return GroupResult((reads[LocalField("effluent", field)], reads[LocalField("waste", field)]))

    def derivatives(
        self,
        state: BSM1TotalizerState,
        inlets: Mapping[str, Stream],
        inputs: Mapping[str, jax.Array],
        params: None,
        outlets: Mapping[str, Stream],
    ) -> BSM1TotalizerState:
        del state, params
        effluent = inlets["effluent"]
        waste = inlets["waste"]
        qualities = effluent.components @ self.composition
        quality_by_name = {name: qualities[index] for index, name in enumerate(BIOLOGY_QUALITIES)}
        pollution = (
            2.0 * quality_by_name["tss"]
            + quality_by_name["cod"]
            + 30.0 * quality_by_name["tkn"]
            + 10.0 * quality_by_name["s_nox"]
            + 2.0 * quality_by_name["bod5"]
        )
        limits = (
            jnp.maximum(quality_by_name["n_tot"] / 18.0 - 1.0, 0.0)
            + jnp.maximum(quality_by_name["cod"] / 100.0 - 1.0, 0.0)
            + jnp.maximum(quality_by_name["s_nh"] / 4.0 - 1.0, 0.0)
            + jnp.maximum(quality_by_name["tss"] / 30.0 - 1.0, 0.0)
            + jnp.maximum(quality_by_name["bod5"] / 10.0 - 1.0, 0.0)
        )
        kla = jnp.stack([inputs[f"kla_{index}"] for index in range(1, 6)])
        q_a, q_r, q_w = inputs["q_a"], inputs["q_r"], inputs["q_w"]
        return BSM1TotalizerState(
            effluent_flow_m3=effluent.flow,
            effluent_load_g=effluent.flow * effluent.components,
            effluent_quality_kg=effluent.flow * pollution / 1000.0,
            aeration_kwh=(8.0 / 1800.0) * jnp.sum(kla * self.volumes),
            pumping_kwh=0.004 * q_a + 0.008 * q_r + 0.05 * q_w,
            mixing_kwh=jnp.sum(jnp.where(kla < (20.0 / 24.0), 0.005 * self.volumes, 0.0)),
            waste_solids_kg=waste.flow * self.schema.tss(waste.components) / 1000.0,
            limit_violation_h=limits,
            kla_h=kla,
            q_a_m3=q_a,
            q_r_m3=q_r,
            q_w_m3=q_w,
            influent_flow_m3=inputs["influent_flow"],
            temperature_h=inputs["temperature"],
        )

    def project(self, state: BSM1TotalizerState, params: None) -> BSM1TotalizerState:
        del params
        return state
