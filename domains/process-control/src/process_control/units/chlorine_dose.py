from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.binding import Binding, NamedAccess, Requirement
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec


@dataclass(frozen=True)
class ChlorineDoseSource:
    """Apply a flow-proportional dose on the conventional mg/L-as-Cl2 basis.

    The Cl2 mass convention follows White's *Handbook of Chlorination and Alternative Disinfectants*, ch. 4.
    """

    schema: ComponentSchema
    binding: Binding
    signal: str

    @classmethod
    def bind(cls, schema: ComponentSchema, channel: str, signal: str) -> ChlorineDoseSource:
        index = schema.index(channel)
        basis = schema.bases[index]
        if basis.unit != "mg/L as Cl2" or basis.reference != "Cl2":
            raise ValueError(f"chlorine dose channel {channel!r} must use mg/L as Cl2, got {basis}")
        access = NamedAccess(writes=(Requirement(channel, basis),))
        return cls(schema, Binding.resolve(access, schema), signal)

    @property
    def signals(self) -> tuple[str, ...]:
        return (self.signal,)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {self.signal: InputFieldSpec((), "mg/L as Cl2")}

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ) -> jax.Array:
        del state, temperature_k
        rate = signals[self.signal] * flow_m3_per_h / volume_m3
        return self.binding.scatter_add(total, jnp.expand_dims(rate, axis=-1))


jax.tree_util.register_dataclass(
    ChlorineDoseSource,
    data_fields=[],
    meta_fields=["schema", "binding", "signal"],
)

CITATION_EXCEPTION: str = 'Maps an applied dose signal into the configured carrier; chlorine demand and reaction kinetics are implemented by the bound chemistry source.'
