"""BSM1 energy equations from Alex et al. (2008), LTH-IEA-7229, Section 6."""

import jax
import jax.numpy as jnp

OXYGEN_TRANSFER_KG_PER_KWH = 1.8
GRAMS_PER_KILOGRAM = 1000.0
KWH_PER_KG_OXYGEN = 1.0 / OXYGEN_TRANSFER_KG_PER_KWH
INTERNAL_RECYCLE_KWH_PER_M3 = 0.004
RETURN_SLUDGE_KWH_PER_M3 = 0.008
WASTE_SLUDGE_KWH_PER_M3 = 0.05


def aeration_energy(kla_per_day: jax.Array, volumes: jax.Array, s_o_sat: float = 8.0) -> jax.Array:
    """Time-averaged aeration energy in kWh/d for KLa in d⁻¹ and volume in m³."""
    kla_volume = jnp.sum(kla_per_day * volumes, axis=-1)
    return s_o_sat / (OXYGEN_TRANSFER_KG_PER_KWH * GRAMS_PER_KILOGRAM) * jnp.mean(kla_volume)


def pumping_energy(q_a: jax.Array, q_r: jax.Array, q_w: jax.Array) -> jax.Array:
    """Time-averaged pumping energy in kWh/d for flows in m³/d."""
    return jnp.mean(
        INTERNAL_RECYCLE_KWH_PER_M3 * q_a
        + RETURN_SLUDGE_KWH_PER_M3 * q_r
        + WASTE_SLUDGE_KWH_PER_M3 * q_w
    )


def mixing_energy(volumes: jax.Array, kla_per_day: jax.Array, unmixed_threshold: float = 20.0) -> jax.Array:
    """Time-averaged mechanical mixing energy in kWh/d for compartments below the KLa threshold."""
    needs_mixing = kla_per_day < unmixed_threshold
    mixing_load = jnp.sum(jnp.where(needs_mixing, 0.005 * volumes, 0.0), axis=-1)
    return 24.0 * jnp.mean(mixing_load)
