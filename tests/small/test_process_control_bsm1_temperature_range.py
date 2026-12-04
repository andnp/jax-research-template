from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.benchmarks.bsm1 import DEFAULT_OBSERVATIONS, TEMPERATURE_SENSOR
from process_control.sensors.response_time import reset, step


def test_bsm1_temperature_sensor_covers_hot_weather_and_keeps_its_scale() -> None:
    """The temperature sensor covers hot weather without changing observation scaling.

    The 25 °C scale remains part of the existing observation contract.
    """
    temperature_observation = next(item for item in DEFAULT_OBSERVATIONS if item.quantity == "temperature")
    sensor = replace(TEMPERATURE_SENSOR, noise_std=0.0)
    state = reset(30.0, sensor, jax.random.key(0))
    _, reading = step(state, jnp.asarray(30.0), sensor, jnp.asarray(1.0 / 60.0))

    assert TEMPERATURE_SENSOR.low == 5.0
    assert TEMPERATURE_SENSOR.high == 35.0
    assert temperature_observation.scale == 25.0
    assert jnp.isclose(reading, 30.0, atol=0.01)
    assert reading > 25.0
