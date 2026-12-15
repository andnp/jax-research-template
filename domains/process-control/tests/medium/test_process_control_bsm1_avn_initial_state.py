import jax.numpy as jnp
from process_control.benchmarks.bsm1 import BSM1_OPEN_LOOP_REACTORS
from process_control.benchmarks.bsm1_avn_initial_state import seeded_reactors
from process_control.units.asm1 import ASM1_SCHEMA
from process_control.units.asmg1.schema import ASMG1_SCHEMA


def test_aob_nob_seed_uses_the_asm1_open_loop_yield_split() -> None:
    """
    Guo & Vanrolleghem (2014), Table 4 p. 157, give 0.18/0.06 yields used to split ASM1 X_BA.
    """
    seeded = seeded_reactors()
    aob = seeded[:, ASMG1_SCHEMA.index("x_aob")]
    nob = seeded[:, ASMG1_SCHEMA.index("x_nob")]
    asm1_x_ba = jnp.asarray(BSM1_OPEN_LOOP_REACTORS)[:, ASM1_SCHEMA.index("x_ba")]

    assert jnp.allclose(aob, asm1_x_ba * 0.75)
    assert jnp.allclose(nob, asm1_x_ba * 0.25)
