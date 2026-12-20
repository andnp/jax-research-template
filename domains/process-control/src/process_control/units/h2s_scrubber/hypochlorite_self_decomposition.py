"""Hypochlorite self-decomposition, second order in OCl-, after Gordon, Adam & Bubnis (1995), J. AWWA 87(6):97, doi:10.1002/j.1551-8833.1995.tb06382.x."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.chemistry.thermo import GAS_CONSTANT_J_PER_MOL_K
from process_control.citations import Citation
from process_control.components import ComponentSchema
from process_control.fields import InputFieldSpec
from process_control.unit_registry import SECONDS_PER_HOUR
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA

_BOLTZMANN_J_PER_K = 1.380649e-23
_PLANCK_J_S = 6.62607015e-34
_ACTIVATION_ENTHALPY_J_PER_MOL = 102_200.0  # Gordon 1995, infinite dilution
_ACTIVATION_ENTROPY_J_PER_MOL_K = -55.2  # Gordon 1995, infinite dilution
_IONIC_STRENGTH_SLOPE = 0.146  # Gordon 1995, eq. 10: log10 k per M of ionic strength
_CHLORATE_TO_OXYGEN_RATIO = 8.3  # Gordon 1995: k_Cl / k_Ox
# 3 OCl- -> ClO3- + 2 Cl-, and 2 OCl- -> O2 + 2 Cl-: the chlorate pathway's share of OCl- lost.
_CHLORATE_SHARE = 3.0 * _CHLORATE_TO_OXYGEN_RATIO / (3.0 * _CHLORATE_TO_OXYGEN_RATIO + 2.0)
_MOL_PER_M3_PER_MOLAR = 1000.0
_FREE_CHLORINE_ROW = LIQUID_SCHEMA.index("free_chlorine")
_CHLORATE_ROW = LIQUID_SCHEMA.index("chlorate")
_CHLORIDE_ROW = LIQUID_SCHEMA.index("chloride")
_SODIUM_ROW = LIQUID_SCHEMA.index("sodium")


def _eyring_rate_constant(temperature_k: jax.Array) -> jax.Array:
    """Second-order rate constant at zero ionic strength, in M^-1 s^-1."""
    return (
        (_BOLTZMANN_J_PER_K * temperature_k / _PLANCK_J_S)
        * jnp.exp(_ACTIVATION_ENTROPY_J_PER_MOL_K / GAS_CONSTANT_J_PER_MOL_K)
        * jnp.exp(-_ACTIVATION_ENTHALPY_J_PER_MOL / (GAS_CONSTANT_J_PER_MOL_K * temperature_k))
    )


@dataclass(frozen=True)
class HypochloriteSelfDecomposition:
    """Second-order OCl- loss to chlorate, chloride and oxygen; oxygen leaves the liquor."""

    schema: ComponentSchema = LIQUID_SCHEMA
    signals: tuple[str, ...] = ()

    @property
    def signal_fields(self) -> Mapping[str, InputFieldSpec]:
        return {}

    def add_to(
        self, total: jax.Array, state: jax.Array, signals: Mapping[str, jax.Array], temperature_k: jax.Array, flow_m3_per_h: jax.Array, volume_m3: jax.Array
    ):
        """Adds the OCl- loss to total in mol/m3/h; state is in mol/m3, and the M^-1 s^-1 rate constant becomes per hour."""
        del flow_m3_per_h, volume_m3
        # The liquor is a 1:1 sodium-salt solution, so its sodium concentration stands in for the ionic strength.
        ionic_strength_molar = state[..., _SODIUM_ROW] / _MOL_PER_M3_PER_MOLAR
        rate_constant = _eyring_rate_constant(temperature_k) * jnp.power(10.0, _IONIC_STRENGTH_SLOPE * ionic_strength_molar)
        # Free chlorine is the family total; the paper's rate law applies above pH 10.5, so this is a lower bound near pH 9.8.
        ocl_molar = jnp.maximum(state[..., _FREE_CHLORINE_ROW], 0.0) / _MOL_PER_M3_PER_MOLAR
        loss = rate_constant * ocl_molar**2 * _MOL_PER_M3_PER_MOLAR * SECONDS_PER_HOUR
        chlorate_gain = loss * _CHLORATE_SHARE / 3.0
        return (
            total.at[..., _FREE_CHLORINE_ROW]
            .add(-loss)
            .at[..., _CHLORATE_ROW]
            .add(chlorate_gain)
            .at[..., _CHLORIDE_ROW]
            .add(loss - chlorate_gain)
        )

CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Gordon', 'Adam', 'Bubnis'),
        year=1995,
        title='Minimizing chlorate ion formation',
        venue='Journal AWWA 87(6), 97–106',
        doi='10.1002/j.1551-8833.1995.tb06382.x',
    ),
)
