"""BSM1 external-carbon stream from Alex et al. (2008), report LTH-IEA-7229."""

import jax
import jax.numpy as jnp

from process_control.components import ComponentSchema
from process_control.fields import Phase
from process_control.streams import Stream

EXTERNAL_CARBON_COD_G_M3 = 400_000.0
EXTERNAL_CARBON_MIN_FLOW_M3_H = 0.0
EXTERNAL_CARBON_MAX_FLOW_M3_H = 5.0 / 24.0


def stream(
    flow_m3_h: jax.Array,
    schema: ComponentSchema,
    temperature_k: jax.Array,
    pressure_pa: jax.Array,
    substrate_component: str = "s_s",
) -> Stream:
    """Create the readily biodegradable COD stream at the BSM1 concentration and flow bound."""
    flow = jnp.clip(flow_m3_h, EXTERNAL_CARBON_MIN_FLOW_M3_H, EXTERNAL_CARBON_MAX_FLOW_M3_H)
    components = jnp.zeros((len(schema.names),)).at[schema.index(substrate_component)].set(EXTERNAL_CARBON_COD_G_M3)
    return Stream(flow, components, temperature_k, pressure_pa, schema, Phase.LIQUID)
