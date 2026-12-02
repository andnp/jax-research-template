"""Hypochlorite self-decomposition follows Gordon, Adam & Bubnis (1995), AWWA Research Foundation."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.components import ComponentSchema
from process_control.temperature.arrhenius import arrhenius
from process_control.units.scrubber_liquid_chemistry import LIQUID_SCHEMA

HYPOCHLORITE_DECAY_RATE = "hypochlorite_decay_per_h"
HYPOCHLORITE_DECAY_ACTIVATION = "hypochlorite_decay_activation_k"
_DECAY_REFERENCE_K = 293.15
_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")


@jax_dataclass
class HypochloriteDecayParams:
    """First-order free-chlorine decay rate at 20 C and its Arrhenius activation temperature (Ea/R)."""

    rate_per_h: float | jax.Array = 0.0
    activation_temperature_k: float | jax.Array = 0.0

    def signals(self):
        return {HYPOCHLORITE_DECAY_RATE: jnp.asarray(self.rate_per_h), HYPOCHLORITE_DECAY_ACTIVATION: jnp.asarray(self.activation_temperature_k)}


@dataclass(frozen=True)
class HypochloriteDecay:
    """Self-decomposition of free chlorine to chloride and oxygen, 2 OCl- -> 2 Cl- + O2."""

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (HYPOCHLORITE_DECAY_RATE, HYPOCHLORITE_DECAY_ACTIVATION)

    def add_to(self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array):
        rate = arrhenius(
            signals[HYPOCHLORITE_DECAY_RATE],
            signals[HYPOCHLORITE_DECAY_ACTIVATION],
            temperature_k,
            _DECAY_REFERENCE_K,
        ) * jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        return total.at[..., _FREE_CHLORINE_ROW].add(-rate).at[..., _CHLORIDE_ROW].add(rate)
