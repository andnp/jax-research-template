from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.binding import Binding, NamedAccess, Requirement
from process_control.citations import Citation
from process_control.components import ComponentSchema, Quantity
from process_control.fields import InputFieldSpec


@jax_dataclass
class StoichiometricDoseParams:
    equivalents_per_mole: jax.Array


@dataclass(frozen=True)
class StoichiometricDoseSource:
    """Add a reagent's stoichiometric equivalents to one carrier channel from its molar-rate signal.

    The equivalent balance for NaOH follows Gustafsson & Waller (1983),
    https://doi.org/10.1016/0009-2509(83)80157-2, and Henson & Seborg (1994),
    https://doi.org/10.1109/87.317975.
    """

    schema: ComponentSchema
    binding: Binding
    signal: str
    params: StoichiometricDoseParams

    @classmethod
    def bind(
        cls,
        schema: ComponentSchema,
        channel: str,
        signal: str,
        params: StoichiometricDoseParams,
    ) -> StoichiometricDoseSource:
        index = schema.index(channel)
        basis = schema.bases[index]
        if basis.quantity is not Quantity.EQUIVALENT or basis.unit != "eq/m3":
            raise ValueError(f"dose channel {channel!r} must use equivalent concentration in eq/m3, got {basis}")
        access = NamedAccess(writes=(Requirement(channel, basis),))
        return cls(schema, Binding.resolve(access, schema), signal, params)

    @property
    def signals(self) -> tuple[str, ...]:
        return (self.signal,)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {self.signal: InputFieldSpec((), "mol/h")}

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ):
        del state, temperature_k, flow_m3_per_h
        rate = signals[self.signal] * self.params.equivalents_per_mole / volume_m3
        return self.binding.scatter_add(total, jnp.expand_dims(rate, axis=-1))


jax.tree_util.register_dataclass(
    StoichiometricDoseSource,
    data_fields=["params"],
    meta_fields=["schema", "binding", "signal"],
)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Gustafsson', 'Waller'),
        year=1983,
        title='Dynamic modeling and reaction invariant control of pH',
        venue='Chemical Engineering Science',
        doi='10.1016/0009-2509(83)80157-2',
        note='Equivalent balance for reagent dosing.',
    ),
    Citation(
        authors=('Henson', 'Seborg'),
        year=1994,
        title='Adaptive nonlinear control of a pH neutralization process',
        venue='IEEE Transactions on Control Systems Technology',
        doi='10.1109/87.317975',
        note='Stoichiometric dose relation used for equivalent-basis input.',
    ),
)
