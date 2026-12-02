import jax.numpy as jnp
from process_control.feeds.bsm1_external_carbon import (
    EXTERNAL_CARBON_COD_G_M3,
    EXTERNAL_CARBON_MAX_FLOW_M3_H,
    stream,
)
from process_control.units.asm1 import ASM1_SCHEMA


def test_bsm1_external_carbon_matches_report_concentration_and_bound() -> None:
    """
    Alex et al. (2008), §7 p. 18 and Table 15 p. 28, give 400,000 g COD/m³ and 0–5 m³/d.
    """
    feed = stream(jnp.asarray(1.0), ASM1_SCHEMA, jnp.asarray(293.15), jnp.asarray(101325.0))

    assert EXTERNAL_CARBON_COD_G_M3 == 400_000.0
    assert EXTERNAL_CARBON_MAX_FLOW_M3_H == 5.0 / 24.0
    assert feed.flow == EXTERNAL_CARBON_MAX_FLOW_M3_H
    assert feed.components[ASM1_SCHEMA.index("s_s")] == EXTERNAL_CARBON_COD_G_M3
    assert jnp.sum(feed.components) == EXTERNAL_CARBON_COD_G_M3
