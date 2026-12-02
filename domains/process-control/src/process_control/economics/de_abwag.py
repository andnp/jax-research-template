"""German AbwAG nitrogen levy from § 9(4)–(5), § 4(4) and the Anlage zu § 3."""

import jax
import jax.numpy as jnp

EUROS_PER_SCHADEINHEIT_YEAR = 35.79
KG_NITROGEN_PER_SCHADEINHEIT = 25.0


def assessed_annual_levy_eur(
    permit_n_mg_l: float | jax.Array,
    annual_flow_m3: float | jax.Array,
    maximum_exceedance_percent: float | jax.Array,
    violation_count: int | jax.Array,
) -> jax.Array:
    """Assess the annual inorganic-N levy, including the compliant reduction and violation surcharge."""
    if isinstance(permit_n_mg_l, (int, float)) and permit_n_mg_l < 0.0:
        raise ValueError("levy limit must be nonnegative")
    if isinstance(annual_flow_m3, (int, float)) and annual_flow_m3 < 0.0:
        raise ValueError("annual flow must be nonnegative")
    permitted_n_kg = permit_n_mg_l * annual_flow_m3 / 1000.0
    compliant_levy = permitted_n_kg / KG_NITROGEN_PER_SCHADEINHEIT * EUROS_PER_SCHADEINHEIT_YEAR
    count = jnp.asarray(violation_count)
    exceedance_share = jnp.maximum(jnp.asarray(maximum_exceedance_percent), 0.0) / 100.0
    surcharge = exceedance_share * jnp.where(count == 1, 0.5, 1.0)
    return jnp.where(count == 0, compliant_levy / 2.0, compliant_levy * (1.0 + surcharge))
