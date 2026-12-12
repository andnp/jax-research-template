import jax.numpy as jnp
from process_control.feeds.asm2d_influent import ASM2D_INFLUENT
from process_control.feeds.bsm1_influent import BSM1_INFLUENT
from process_control.units.asm2d_kinetics import ASM2D_SCHEMA


def test_asm2d_influent_extends_the_bsm1_vector_in_schema_order() -> None:
    """The ASM2d feed retains every BSM1 value and appends its four named channels."""
    assert ASM2D_SCHEMA.names[13:] == ("s_po4", "x_pao", "x_pha", "x_pp")
    assert ASM2D_INFLUENT.shape == (17,)
    assert jnp.array_equal(ASM2D_INFLUENT[:13], BSM1_INFLUENT)
    assert jnp.array_equal(ASM2D_INFLUENT[13:], jnp.array([6.0, 0.0, 0.0, 0.0]))
