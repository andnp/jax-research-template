"""Drinking-water TSS, DOC, and chlorine-demand relations.

DOC removal is a reduced-order assumption informed by Edwards (1997), JAWWA
89(5):78; it is not calibrated to a particular water source.
"""

import jax
import jax.numpy as jnp

from process_control.chemistry.coagulation import CoagulationParams, coagulate
from process_control.citations import Citation
from process_control.rate_laws.monod import monod


def coagulated_tss(
    turbidity: jax.Array,
    dose: jax.Array,
    tss_per_turbidity: jax.Array,
    params: CoagulationParams,
) -> tuple[jax.Array, jax.Array]:
    raw_tss = turbidity * tss_per_turbidity
    return coagulate_tss(raw_tss, turbidity, dose, params)


def coagulate_tss(
    feed_tss: jax.Array,
    turbidity: jax.Array,
    dose: jax.Array,
    params: CoagulationParams,
) -> tuple[jax.Array, jax.Array]:
    """Apply the shared dose response to a measured feed TSS concentration."""
    return coagulate(feed_tss, turbidity, dose, params)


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


def chlorine_demand(
    permeate_tss: jax.Array,
    permeate_doc: jax.Array,
    demand_per_tss: float,
    demand_per_doc: float,
) -> jax.Array:
    """Estimate chlorine demand from the membrane permeate quality."""
    return permeate_tss * demand_per_tss + permeate_doc * demand_per_doc
CITATIONS: tuple[Citation, ...] = (
    Citation(
        authors=('Edwards',),
        year=1997,
        title='Predicting DOC Removal During Enhanced Coagulation',
        venue='Journal AWWA',
        note='Qualitative basis for the reduced-order DOC removal relationship; coefficients are benchmark choices.',
    ),
)
