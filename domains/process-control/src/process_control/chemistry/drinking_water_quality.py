"""Benchmark NTU:TSS and DOC relations; DOC removal follows Edwards (1997), JAWWA 89(5):78."""

import jax
import jax.numpy as jnp

from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.rate_laws.monod import monod


def coagulated_tss(
    turbidity: jax.Array,
    dose: jax.Array,
    tss_per_turbidity: jax.Array,
    params: CoagulationParams,
) -> tuple[jax.Array, jax.Array]:
    raw_tss = turbidity * tss_per_turbidity
    return coagulate(raw_tss, turbidity, dose, params)


def permeate_doc(
    turbidity: jax.Array,
    mean_turbidity: float,
    raw_doc: jax.Array,
    doc_per_ntu: float,
    coag_dose: jax.Array,
    removal_max: float,
    removal_half_dose: float,
) -> jax.Array:
    doc_removal = removal_max * monod(coag_dose, removal_half_dose)
    raw_doc_now = jnp.clip(raw_doc + doc_per_ntu * (turbidity - mean_turbidity), 2.0, 10.0)
    return raw_doc_now * (1.0 - doc_removal)
