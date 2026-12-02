import jax.numpy as jnp
from process_control.actuators.duty_cycle import is_on


def test_duty_cycle_switches_off_at_the_requested_fraction() -> None:
    """
    A 50% duty cycle is on before its midpoint and off at and after it.
    """
    assert jnp.array_equal(is_on(jnp.array([0.0, 11.0, 12.0, 23.0]), 0.5, 24.0), jnp.array([True, True, False, False]))


def test_one_minute_duty_fraction_quantizes_to_one_of_24_intervals() -> None:
    """
    A one-minute interval in a 24-minute cycle realizes the smallest BSM1 fraction, 1/24.
    """
    times = jnp.arange(24.0)

    assert jnp.array_equal(is_on(times, 1.0 / 24.0, 24.0), jnp.arange(24) == 0)


def test_duty_cycle_clips_fraction_to_physical_bounds() -> None:
    """
    Fractions below zero or above one produce always-off or always-on schedules.
    """
    times = jnp.array([0.0, 12.0, 23.0])

    assert jnp.array_equal(is_on(times, -1.0, 24.0), jnp.zeros(3, dtype=bool))
    assert jnp.array_equal(is_on(times, 2.0, 24.0), jnp.ones(3, dtype=bool))
