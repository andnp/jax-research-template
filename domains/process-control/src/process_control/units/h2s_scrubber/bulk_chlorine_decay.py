"""First-order bulk chlorine decay by reactions with the liquor's reductants, k_b·C with an Arrhenius temperature factor,
after Powell et al. (2000), Water Research 34(1):117, doi:10.1016/S0043-1354(99)00097-4 (eqs 1 and 3)."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec
from process_control.temperature.arrhenius import arrhenius
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA

BULK_CHLORINE_DECAY_RATE = "bulk_chlorine_decay_per_h"
BULK_CHLORINE_DECAY_ACTIVATION = "bulk_chlorine_decay_activation_k"
_DECAY_REFERENCE_K = 293.15
_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")


@jax_dataclass
class BulkChlorineDecayParams:
    """First-order free-chlorine decay rate at 20 C and its Arrhenius activation temperature (Ea/R)."""

    rate_per_h: float | jax.Array = 0.0
    activation_temperature_k: float | jax.Array = 0.0

    def signals(self):
        return {BULK_CHLORINE_DECAY_RATE: jnp.asarray(self.rate_per_h), BULK_CHLORINE_DECAY_ACTIVATION: jnp.asarray(self.activation_temperature_k)}


@dataclass(frozen=True)
class BulkChlorineDecay:
    """Free chlorine lost to the liquor's reductants, leaving chloride; the rate is first order in chlorine."""

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (BULK_CHLORINE_DECAY_RATE, BULK_CHLORINE_DECAY_ACTIVATION)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {
            BULK_CHLORINE_DECAY_RATE: InputFieldSpec((), "h-1"),
            BULK_CHLORINE_DECAY_ACTIVATION: InputFieldSpec((), "K"),
        }

    def add_to(
        self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, flow_m3_per_h: jax.Array, volume_m3: jax.Array
    ):
        del flow_m3_per_h, volume_m3
        # Powell et al. (2000) Table 1 and Fig. 1 give k_b from 0.01 to 0.74 1/h, with fitted E/R from 4,660 to 9,560 K (mean 7,300 K).
        # Reductants are in excess, so the loss is pseudo-first order in chlorine (Powell eq. 10 discussion).
        rate = arrhenius(
            signals[BULK_CHLORINE_DECAY_RATE],
            signals[BULK_CHLORINE_DECAY_ACTIVATION],
            temperature_k,
            _DECAY_REFERENCE_K,
        ) * jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        return total.at[..., _FREE_CHLORINE_ROW].add(-rate).at[..., _CHLORIDE_ROW].add(rate)

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('J. R. Powell', 'N. B. Hallam', 'J. West', 'C. F. Forster', 'J. Simms'),
        year=2000,
        title='Factors which control bulk chlorine decay rates',
        venue='Water Research 34(1), 117–126',
        doi='10.1016/S0043-1354(99)00097-4',
    ),
)
