"""Routed ferric dose for phosphate removal and alkalinity consumption in a reactive CSTR.

The dose response follows the reduced-order precipitation law in
`process_control.chemistry.precipitation`, based on Szabó et al. (2008),
Water Environment Research 80(5):407–416, https://doi.org/10.2175/106143008X268498.
Ferric hydrolysis alkalinity demand follows the FeCl3 stoichiometry documented
by that law and the WEF Manual of Practice No. 8.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.binding import Binding, NamedAccess, Requirement
from process_control.chemistry.precipitation import PrecipitationParams, precipitate
from process_control.citations import Citation
from process_control.components import ComponentSchema, Quantity
from process_control.fields import InputFieldSpec

IRON_DOSE = "iron_dose"
INFLUENT_FLOW = "influent_flow"
DEFAULT_PRECIPITATION_PARAMS = PrecipitationParams()


@dataclass(frozen=True)
class IronPhosphateSource:
    """Apply influent Fe dosing as CSTR phosphate and alkalinity rates.

    Precipitation uses the configured synthetic contact time; the benchmark
    sets it to one 0.02 h control interval (72 seconds). This interval-local
    contact time is a synthetic assumption, not a published kinetic constant.
    """

    schema: ComponentSchema
    binding: Binding
    precipitation_time_h: float
    precipitation: PrecipitationParams = DEFAULT_PRECIPITATION_PARAMS

    @classmethod
    def bind(
        cls,
        schema: ComponentSchema,
        precipitation: PrecipitationParams = DEFAULT_PRECIPITATION_PARAMS,
        precipitation_time_h: float = 0.02,
    ) -> IronPhosphateSource:
        if precipitation_time_h <= 0.0:
            raise ValueError("precipitation time must be positive")
        phosphate_index = schema.index("s_po4")
        alkalinity_index = schema.index("s_alk")
        phosphate_basis = schema.bases[phosphate_index]
        alkalinity_basis = schema.bases[alkalinity_index]
        if phosphate_basis.unit not in {"mg P/L", "g/m3"} or phosphate_basis.quantity is not Quantity.ELEMENT:
            raise ValueError(f"s_po4 must use a mass concentration in P, got {phosphate_basis}")
        if alkalinity_basis.unit != "mol/m3" or alkalinity_basis.quantity is not Quantity.EQUIVALENT:
            raise ValueError(f"s_alk must use mol/m3 equivalent, got {alkalinity_basis}")
        access = NamedAccess(
            reads=(Requirement("s_po4", phosphate_basis),),
            writes=(Requirement("s_po4", phosphate_basis), Requirement("s_alk", alkalinity_basis)),
        )
        return cls(schema, Binding.resolve(access, schema), precipitation_time_h, precipitation)

    @property
    def signals(self) -> tuple[str, ...]:
        return IRON_DOSE, INFLUENT_FLOW

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {IRON_DOSE: InputFieldSpec((), "mg Fe/L"), INFLUENT_FLOW: InputFieldSpec((), "m3/h")}

    def add_to(
        self,
        total: jax.Array,
        state: jax.Array,
        signals: Mapping[str, jax.Array],
        temperature_k: jax.Array,
        flow_m3_per_h: jax.Array,
        volume_m3: jax.Array,
    ) -> jax.Array:
        del temperature_k, flow_m3_per_h
        dose_rate = signals[IRON_DOSE] * signals[INFLUENT_FLOW] / volume_m3
        phosphate = self.binding.gather(state)[..., 0]
        precipitation_time = jnp.asarray(self.precipitation_time_h)
        residual, _fe_consumed = precipitate(
            jnp.maximum(phosphate, 0.0), dose_rate * precipitation_time, self.precipitation
        )
        residual_rate = (residual - phosphate) / precipitation_time
        alkalinity_rate = -self.precipitation.alk_per_fe * dose_rate / self.precipitation.mw_fe
        rates = jnp.stack((residual_rate, alkalinity_rate), axis=-1)
        return self.binding.scatter_add(total, rates)


jax.tree_util.register_dataclass(
    IronPhosphateSource,
    data_fields=[],
    meta_fields=["schema", "binding", "precipitation_time_h", "precipitation"],
)
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Szabó et al.',),
        year=2008,
        title='Significance of Design and Operational Variables in Chemical Phosphorus Removal',
        venue='Water Environment Research',
        doi='10.2175/106143008X268498',
        note='Practical Fe:P ratios and reduced-order precipitation model.',
    ),
    Citation(
        authors=('Water Environment Federation',),
        year=2009,
        title='Design of Municipal Wastewater Treatment Plants, Manual of Practice No. 8, 5th ed.',
        venue='WEF Press',
        note='Ferric dosing and hydrolysis practice context.',
    ),
)
