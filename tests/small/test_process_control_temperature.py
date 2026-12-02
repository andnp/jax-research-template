import jax.numpy as jnp
from process_control.scenarios.temperature import seasonal_temperature


def test_seasonal_temperature_starts_at_the_mean() -> None:
    """A zero-phase sinusoid starts at the annual mean and reaches its maximum after one quarter-period."""
    temperatures = seasonal_temperature(jnp.array([0.0, 91.0]), jnp.array(0.0), 15.0, 5.0, 364.0)

    assert jnp.allclose(temperatures, jnp.array([15.0, 20.0]))


def test_seasonal_temperature_phase_shifts_the_profile() -> None:
    """A quarter-cycle phase starts the profile at its maximum."""
    temperature = seasonal_temperature(jnp.array(0.0), jnp.array(0.25), 15.0, 5.0, 364.0)

    assert jnp.allclose(temperature, 20.0)
