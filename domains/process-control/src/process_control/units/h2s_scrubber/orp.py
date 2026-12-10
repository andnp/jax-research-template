"""Electrode ORP and pH readings of the scrubber liquor."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from process_control.chemistry.redox import HYPOCHLOROUS_CHLORIDE, SULFATE_SULFIDE, ElectrodeCalibration, electrode_potential_mv
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.speciation import form, speciate

# Keeps the Nernst logarithm finite where a couple's species is exactly absent.
_REDOX_FLOOR_MOL_PER_M3 = 1e-9


def liquor_readings(concentrations: jax.Array, temperature_c: jax.Array, calibration: ElectrodeCalibration):
    temperature_k = temperature_c + 273.15
    result = speciate(concentrations, temperature_k)
    return result.ph, orp_mv(concentrations, result.ph, result.forms_mol_per_m3, temperature_k, calibration), result.converged


def orp_mv(concentrations: jax.Array, ph: jax.Array, speciation_forms: jax.Array, temperature_k: ArrayLike, calibration: ElectrodeCalibration):
    """Electrode ORP: HOCl/Cl- while chlorine is in excess, else the SO4--/HS- couple."""
    index = LIQUID_SCHEMA.index
    floor = _REDOX_FLOOR_MOL_PER_M3
    chlorine = electrode_potential_mv(
        HYPOCHLOROUS_CHLORIDE,
        jnp.maximum(form(speciation_forms, "HOCl"), floor),
        jnp.maximum(concentrations[..., index("chloride")], floor),
        ph,
        temperature_k,
        calibration,
    )
    sulfur = electrode_potential_mv(
        SULFATE_SULFIDE,
        jnp.maximum(form(speciation_forms, "SO4--"), floor),
        jnp.maximum(form(speciation_forms, "HS-"), floor),
        ph,
        temperature_k,
        calibration,
    )
    oxidising = concentrations[..., index("free_chlorine")] > concentrations[..., index("total_sulfide")]
    return jnp.where(oxidising, chlorine, sulfur)
