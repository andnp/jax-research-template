"""Saturating Monod uptake of one dissolved component in a reactive CSTR."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec
from process_control.rate_laws.monod import monod


@dataclass(frozen=True)
class MonodUptakeSource:
    """Remove `component` at ``r_max * S / (K + S)`` per unit volume, after Monod (1949), Annu. Rev. Microbiol. 3:371.

    The maximum rate and half-saturation are mutable node parameters on the containing ``ReactiveCSTR``,
    looked up under the caller's names so several uptakes can share one reactor.
    """

    schema: ComponentSchema
    component: str
    max_rate_parameter: str
    half_saturation_parameter: str

    @property
    def signals(self) -> tuple[str, ...]:
        return ()

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {}

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return (self.max_rate_parameter, self.half_saturation_parameter)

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
        index = self.schema.index(self.component)
        substrate = jnp.maximum(state[..., index], 0.0)
        rate = signals[self.max_rate_parameter] * monod(substrate, signals[self.half_saturation_parameter])
        return total.at[..., index].add(-rate)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Monod',),
        year=1949,
        title='The growth of bacterial cultures',
        venue='Annual Review of Microbiology 3, 371–394',
    ),
)
