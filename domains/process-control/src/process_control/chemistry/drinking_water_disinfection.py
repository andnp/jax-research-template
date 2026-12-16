"""Benchmark chlorine-demand assumptions with bulk decay from Powell et al. (2000)."""

import jax
import jax.numpy as jnp

from process_control.chemistry.demand_consumption import bulk_decay


def chlorine_residual(
    permeate_tss: jax.Array,
    permeate_doc: jax.Array,
    dose: jax.Array,
    q_permeate: jax.Array,
    demand_per_tss: float,
    demand_per_doc: float,
    basin_volume: jax.Array,
    decay_rate: float,
) -> tuple[jax.Array, jax.Array]:
    demand = permeate_tss * demand_per_tss + permeate_doc * demand_per_doc
    contact_time = basin_volume / jnp.maximum(q_permeate, 1e-6)
    applied_chlorine = dose - demand
    residual = jnp.maximum(0.0, bulk_decay(applied_chlorine, decay_rate, contact_time))
    return residual, contact_time

CITATION_EXCEPTION: str = "No verified published source covers every equation and parameter in this module."
