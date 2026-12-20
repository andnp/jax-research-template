from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec
from process_control.rate_laws.monod import monod
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA

FREE_CHLORINE_DEMAND = "free_chlorine_demand_mol_per_m3_h"
FREE_CHLORINE_DEMAND_HALF_SATURATION = "free_chlorine_demand_half_saturation_mol_per_m3"
_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")


@jax_dataclass
class FreeChlorineDemandParams:
    """Maximum free-chlorine demand per m3 of liquor and its half-saturation concentration."""

    rate_mol_per_m3_h: float | jax.Array = 0.0
    half_saturation_mol_per_m3: float | jax.Array = 0.1

    def signals(self):
        return {
            FREE_CHLORINE_DEMAND: jnp.asarray(self.rate_mol_per_m3_h),
            FREE_CHLORINE_DEMAND_HALF_SATURATION: jnp.asarray(self.half_saturation_mol_per_m3),
        }


@dataclass(frozen=True)
class FreeChlorineDemand:
    """Consumption by co-absorbed reductants, saturating in free chlorine (Monod form)."""

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (FREE_CHLORINE_DEMAND, FREE_CHLORINE_DEMAND_HALF_SATURATION)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            FREE_CHLORINE_DEMAND: InputFieldSpec((), "mol/m3/h"),
            FREE_CHLORINE_DEMAND_HALF_SATURATION: InputFieldSpec((), "mol/m3"),
        }

    def add_to(
        self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, flow_m3_per_h: jax.Array, volume_m3: jax.Array
    ):
        del temperature_k, flow_m3_per_h, volume_m3
        free_chlorine = jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        rate = signals[FREE_CHLORINE_DEMAND] * monod(free_chlorine, signals[FREE_CHLORINE_DEMAND_HALF_SATURATION])
        return total.at[..., _FREE_CHLORINE_ROW].add(-rate).at[..., _CHLORIDE_ROW].add(rate)

CITATION_EXCEPTION: str = (
    'Adapts supplied demand coefficients to the scrubber free-chlorine state; '
    'coefficients are caller configuration and shared kinetics live in '
    'chemistry.demand_consumption.'
)
