import jax.numpy as jnp
from process_control.benchmarks.bsm1 import BSM1_OPEN_LOOP_LAYER_TSS, BSM1_OPEN_LOOP_REACTORS
from process_control.plants.activated_sludge import BSM1_LAYOUT, settled_state


def test_zero_tss_feed_gives_finite_settler_state() -> None:
    """A reactor with no solids must settle to zero solids, not NaN from a 0/0 particulate split."""
    reactors = jnp.zeros_like(jnp.array(BSM1_OPEN_LOOP_REACTORS))
    layer_tss = jnp.array(BSM1_OPEN_LOOP_LAYER_TSS)

    settler = settled_state(BSM1_LAYOUT, reactors, layer_tss)["settler"]

    assert bool(jnp.all(jnp.isfinite(settler)))
    assert bool(jnp.all(settler == 0.0))
