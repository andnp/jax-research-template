"""Ideal charge-balance speciation of the scrubber liquor."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control.chemistry.speciation import DEFAULT_CONTROLS, SolveControls, evaluate_constants, solve_ideal_charge_balance
from process_control.units.h2s_scrubber.liquor import LIQUID_BASIS


def speciate(concentrations: jax.Array, temperature_k: ArrayLike, controls: SolveControls = DEFAULT_CONTROLS):
    """Ideal charge-balance speciation of liquor concentrations over `LIQUID_SCHEMA`."""
    constants = evaluate_constants(LIQUID_BASIS.speciation, jnp.asarray(temperature_k))
    return solve_ideal_charge_balance(
        LIQUID_BASIS.speciation,
        LIQUID_BASIS.family_totals(concentrations),
        LIQUID_BASIS.strong_charge(concentrations),
        constants,
        controls,
    )


def form(speciation_forms: jax.Array, name: str):
    """One speciated form's concentration (mol/m3) by species name."""
    return speciation_forms[..., LIQUID_BASIS.speciation.form_names.index(name)]

CITATION_EXCEPTION: str = 'Solves scrubber liquor charge balance with supplied equilibrium records under ideal activities; it introduces no independent equilibrium constants.'
