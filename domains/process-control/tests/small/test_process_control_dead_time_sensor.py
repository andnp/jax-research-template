"""Dead-time sensor: whole-sample transport delay with a dynamic delay parameter."""

import jax
import jax.numpy as jnp
import pytest
from process_control.sensors.dead_time import DeadTimeParams, DeadTimeSensor

PERIOD_H = 1.0 / 60.0


def _readings(delay_samples: float, values: tuple[float, ...], max_samples: int = 2) -> list[float]:
    sensor = DeadTimeSensor(max_samples)
    params = DeadTimeParams(jnp.asarray(delay_samples * PERIOD_H))
    state = sensor.reset(jnp.asarray(0.0), jax.random.key(0), params)
    readings = [float(sensor.reading(state))]
    for value in values:
        state, reading = sensor.sample(state, jnp.asarray(value), params, PERIOD_H, jax.random.key(0))
        readings.append(float(reading))
    return readings


def test_zero_delay_reports_the_current_sample() -> None:
    """Without dead time the reading is the value just sampled."""
    assert _readings(0.0, (1.0, 2.0, 3.0)) == [0.0, 1.0, 2.0, 3.0]


def test_one_sample_delay_repeats_the_initial_reading_first() -> None:
    """One period of dead time reports the previous sample, repeating the initial value once."""
    assert _readings(1.0, (1.0, 2.0, 3.0)) == [0.0, 0.0, 1.0, 2.0]


def test_fractional_delay_interpolates_between_neighbouring_samples() -> None:
    """Half a period of dead time reports the mean of the current and previous samples."""
    assert _readings(0.5, (1.0, 2.0, 3.0)) == pytest.approx([0.0, 0.5, 1.5, 2.5])


def test_delay_beyond_the_history_is_limited_to_it() -> None:
    """A delay longer than the kept history reports the oldest kept sample."""
    assert _readings(5.0, (1.0, 2.0, 3.0), max_samples=1) == [0.0, 0.0, 1.0, 2.0]


def test_delay_is_a_traced_parameter() -> None:
    """One compiled sample serves every delay, so the delay can be fitted or vmapped."""
    sensor = DeadTimeSensor(1)

    @jax.jit
    def second_reading(delay_h: jax.Array) -> jax.Array:
        params = DeadTimeParams(delay_h)
        state = sensor.reset(jnp.asarray(0.0), jax.random.key(0), params)
        state, _ = sensor.sample(state, jnp.asarray(1.0), params, PERIOD_H, jax.random.key(0))
        return sensor.sample(state, jnp.asarray(2.0), params, PERIOD_H, jax.random.key(0))[1]

    assert [float(second_reading(jnp.asarray(delay))) for delay in (0.0, PERIOD_H)] == pytest.approx([2.0, 1.0])


def test_rejects_negative_history() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        DeadTimeSensor(-1)
