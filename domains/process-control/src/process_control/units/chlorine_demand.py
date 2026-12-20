"""Reduced-order fast demand and bulk chlorine decay for a contact reactor."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.chemistry.demand_model import BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec

CHLORINE_DEMAND_TAU = "chlorine_demand_tau_h"
CHLORINE_BULK_DECAY_RATE = "chlorine_bulk_decay_rate_per_h"


@dataclass(frozen=True)
class ChlorineDemandSource:
    """Fast pool consumption and first-order bulk loss using Haas and Karra's reduced-order model.

    The source parameters are mutable node parameters on the containing ``ReactiveCSTR``. Fast demand is
    the 1984 Haas and Karra approximation; bulk decay is the pseudo-first-order model described by
    Powell et al. (2000), Water Research 34(1), https://doi.org/10.1016/S0043-1354(99)00097-4.
    """

    schema: ComponentSchema

    @property
    def signals(self) -> tuple[str, ...]:
        return ()

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {}

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return (CHLORINE_DEMAND_TAU, CHLORINE_BULK_DECAY_RATE)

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
        chlorine_index = self.schema.index("free_chlorine")
        demand_index = self.schema.index("demand")
        ammonia_index = self.schema.index("ammonia_n")
        chlorine = jnp.maximum(state[..., chlorine_index], 0.0)
        demand = jnp.maximum(state[..., demand_index], 0.0)
        ammonia = jnp.maximum(state[..., ammonia_index], 0.0)
        tau_h = signals[CHLORINE_DEMAND_TAU]
        fast_rate = jnp.minimum(chlorine, demand) / tau_h
        ammonia_demand = BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO * ammonia
        ammonia_fraction = jnp.where(demand > 0.0, ammonia_demand / demand, 0.0)
        ammonia_rate = jnp.minimum(
            fast_rate * ammonia_fraction / BREAKPOINT_CL2_TO_NH3_N_MASS_RATIO,
            ammonia / tau_h,
        )
        return (
            total.at[..., chlorine_index].add(-fast_rate - signals[CHLORINE_BULK_DECAY_RATE] * chlorine)
            .at[..., demand_index]
            .add(-fast_rate)
            .at[..., ammonia_index]
            .add(-ammonia_rate)
        )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('J. R. Powell', 'N. B. Hallam', 'J. West', 'C. F. Forster', 'J. Simms'),
        year=2000,
        title='Factors which control bulk chlorine decay rates',
        venue='Water Research 34(1), 117–126',
        doi='10.1016/S0043-1354(99)00097-4',
    ),
)
