import jax.numpy as jnp
from process_control.chemistry.drinking_water_disinfection import chlorine_residual


def test_residual_applies_quality_demand_before_basin_decay() -> None:
    """The benchmark subtracts TSS/DOC demand before first-order contact decay."""
    residual, contact_time = chlorine_residual(
        jnp.array(1.0), jnp.array(2.0), jnp.array(3.0), jnp.array(100.0), 0.02, 0.4, jnp.array(200.0), 0.3
    )

    assert jnp.allclose(contact_time, 2.0)
    assert jnp.allclose(residual, (3.0 - (1.0 * 0.02 + 2.0 * 0.4)) * jnp.exp(-0.3 * 2.0))


def test_contact_time_uses_the_basin_volume_and_flow_floor() -> None:
    """Contact time is volume divided by permeate flow, with the existing low-flow guard."""
    _, normal = chlorine_residual(jnp.array(0.0), jnp.array(0.0), jnp.array(5.0), jnp.array(50.0), 0.02, 0.4, jnp.array(200.0), 0.3)
    _, stalled = chlorine_residual(jnp.array(0.0), jnp.array(0.0), jnp.array(5.0), jnp.array(0.0), 0.02, 0.4, jnp.array(200.0), 0.3)

    assert jnp.allclose(normal, 4.0)
    assert jnp.allclose(stalled, 200.0 / 1e-6)


def test_negative_applied_chlorine_is_clamped_to_zero() -> None:
    """Demand exceeding the dose cannot produce a negative residual."""
    residual, _ = chlorine_residual(
        jnp.array(100.0), jnp.array(10.0), jnp.array(0.0), jnp.array(200.0), 0.02, 0.4, jnp.array(200.0), 0.3
    )

    assert float(residual) == 0.0
