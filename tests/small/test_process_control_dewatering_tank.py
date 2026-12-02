import jax.numpy as jnp
from process_control.units.dewatering_tank import DewateringTankState, add_inflow, remove_throughput


def test_inflow_mixes_volume_and_solids_before_press_draw() -> None:
    """The tank concentration reflects initial and incoming dry solids."""
    state = DewateringTankState(volume=jnp.array(9.0), solids=jnp.array(9.0))

    mixed = add_inflow(state, jnp.array(2000.0), jnp.array(2.0), jnp.array(1.0))

    assert jnp.allclose(mixed.state.volume, 11.0)
    assert jnp.allclose(mixed.state.solids, 13.0)
    assert jnp.allclose(mixed.tss, 1e3 * 13.0 / 11.0)


def test_press_draw_uses_mixed_tss_before_overflow() -> None:
    """Press withdrawal precedes overflow and both use the pre-draw TSS."""
    state = DewateringTankState(volume=jnp.array(9.0), solids=jnp.array(9.0))
    mixed = add_inflow(state, jnp.array(1000.0), jnp.array(4.0), jnp.array(1.0))

    result = remove_throughput(mixed, jnp.array(2.0), jnp.array(10.0), jnp.array(1.0))

    assert jnp.allclose(result.overflow_volume, 1.0)
    assert jnp.allclose(result.overflow_solids, 1.0)
    assert jnp.allclose(result.state.volume, 10.0)
    assert jnp.allclose(result.state.solids, 10.0)


def test_no_overflow_preserves_the_remaining_solids() -> None:
    """A below-capacity inventory retains exactly the unprocessed solids."""
    mixed = add_inflow(
        DewateringTankState(volume=jnp.array(20.0), solids=jnp.array(40.0)),
        jnp.array(2000.0),
        jnp.array(5.0),
        jnp.array(1.0),
    )

    result = remove_throughput(mixed, jnp.array(10.0), jnp.array(60.0), jnp.array(1.0))

    assert jnp.allclose(result.overflow_volume, 0.0)
    assert jnp.allclose(result.overflow_solids, 0.0)
    assert jnp.allclose(result.state.volume, 15.0)
    assert jnp.allclose(result.state.solids, 30.0)
