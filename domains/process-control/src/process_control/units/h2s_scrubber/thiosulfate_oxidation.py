"""Thiosulfate oxidation stoichiometry follows the hypochlorite reaction in US Patent 4,908,215."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA

THIOSULFATE_OXIDATION_RATE = "thiosulfate_oxidation_m3_per_mol_h"
# S2O3-- + 4 OCl- + 2 OH- -> 2 SO4-- + 4 Cl- + H2O
_CHLORINE_PER_THIOSULFATE = 4.0
_SULFATE_PER_THIOSULFATE = 2.0
_THIOSULFATE_ROW = LIQUID_SCHEMA.index("thiosulfate")
_SULFATE_ROW = LIQUID_SCHEMA.index("total_sulfate")
_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")


@jax_dataclass
class ThiosulfateOxidationParams:
    """Second-order rate of retained thiosulfate's oxidation to sulfate by free chlorine."""

    rate_m3_per_mol_h: float | jax.Array = 0.0

    def signals(self):
        return {THIOSULFATE_OXIDATION_RATE: jnp.asarray(self.rate_m3_per_mol_h)}


@dataclass(frozen=True)
class ThiosulfateOxidation:
    """Retained thiosulfate is oxidised to sulfate by free chlorine at k [S2O3] [Cl2]."""

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = (THIOSULFATE_OXIDATION_RATE,)

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {THIOSULFATE_OXIDATION_RATE: InputFieldSpec((), "m3/mol/h")}

    def add_to(
        self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, flow_m3_per_h: jax.Array, volume_m3: jax.Array
    ):
        del temperature_k, flow_m3_per_h, volume_m3
        free_chlorine = jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0)
        rate = signals[THIOSULFATE_OXIDATION_RATE] * jnp.maximum(state[..., _THIOSULFATE_ROW], 0.0) * free_chlorine
        chlorine = _CHLORINE_PER_THIOSULFATE * rate
        return (
            total.at[..., _THIOSULFATE_ROW].add(-rate)
            .at[..., _SULFATE_ROW].add(_SULFATE_PER_THIOSULFATE * rate)
            .at[..., _FREE_CHLORINE_ROW].add(-chlorine)
            .at[..., _CHLORIDE_ROW].add(chlorine)
        )
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Perlman',),
        year=1990,
        title='Hypochlorite compositions containing thiosulfate and use thereof',
        venue='US Patent 4,908,215',
        url='https://patents.google.com/patent/US4908215A/en',
        note='Hypochlorite–thiosulfate reaction context; this module uses the stated sulfate stoichiometry.',
    ),
)
