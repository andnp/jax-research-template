"""Electrode ORP and pH readings of the scrubber liquor."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from process_control.chemistry.redox import HYPOCHLOROUS_CHLORIDE, ElectrodeCalibration, electrode_potential_mv
from process_control.units.h2s_scrubber.liquor import LIQUID_SCHEMA
from process_control.units.h2s_scrubber.speciation import form, speciate


def liquor_readings(concentrations: jax.Array, temperature_c: jax.Array, calibration: ElectrodeCalibration):
    temperature_k = temperature_c + 273.15
    result = speciate(concentrations, temperature_k)
    hocl = form(result.forms_mol_per_m3, "HOCl")
    orp_in_domain = hocl > calibration.low_signal_hocl_mol_per_m3
    orp = orp_mv(concentrations, result.ph, result.forms_mol_per_m3, temperature_k, calibration)
    return result.ph, orp, result.converged, orp_in_domain


def orp_mv(concentrations: jax.Array, ph: jax.Array, speciation_forms: jax.Array, temperature_k: ArrayLike, calibration: ElectrodeCalibration):
    """Electrode ORP from the HOCl/Cl- couple, less the labelled reduced-sulfur term."""
    index = LIQUID_SCHEMA.index
    floor = calibration.low_signal_hocl_mol_per_m3
    # Chloride is never near zero in practice; the floor only keeps its logarithm finite.
    chlorine = electrode_potential_mv(
        HYPOCHLOROUS_CHLORIDE,
        jnp.maximum(form(speciation_forms, "HOCl"), floor),
        jnp.maximum(concentrations[..., index("chloride")], floor),
        ph,
        temperature_k,
        calibration,
    )
    reduced_sulfur = concentrations[..., index("total_sulfide")] + concentrations[..., index("thiosulfate")]
    return chlorine - calibration.reduced_sulfur_mv_per_decade * jnp.log10(1.0 + reduced_sulfur / calibration.reduced_sulfur_scale_mol_per_m3)

CITATION_EXCEPTION: str = (
    'Maps a calibrated electrode observation and pH into a scrubber signal; fitted '
    'electrode coefficients belong to the repository calibration, while the shared '
    'Nernst relation is in chemistry.redox.'
)
