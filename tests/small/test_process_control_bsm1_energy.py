import jax.numpy as jnp
from process_control.economics.bsm1_energy import aeration_energy, pumping_energy


def test_aeration_energy_matches_the_published_time_average() -> None:
    """Use KLa-volume loading and the oxygen-transfer conversion in the BSM1 equation."""
    kla = jnp.array([[100.0, 50.0], [200.0, 150.0]])
    volumes = jnp.array([10.0, 20.0])

    expected = 8.0 / (1.8 * 1000.0) * jnp.mean(jnp.array([2000.0, 5000.0]))

    assert jnp.allclose(aeration_energy(kla, volumes), expected)


def test_pumping_energy_uses_each_bsm1_flow_coefficient() -> None:
    """Weight internal recycle, return sludge, and waste flows by their BSM1 factors."""
    q_a = jnp.array([100.0, 200.0])
    q_r = jnp.array([50.0, 75.0])
    q_w = jnp.array([10.0, 20.0])

    expected = jnp.mean(0.004 * q_a + 0.008 * q_r + 0.05 * q_w)

    assert jnp.allclose(pumping_energy(q_a, q_r, q_w), expected)
