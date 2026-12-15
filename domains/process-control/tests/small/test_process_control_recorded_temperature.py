import jax.numpy as jnp
import pytest
from process_control.feeds.air_temperature import air_temperature_record
from process_control.scenarios.temperature import wastewater_temperature
from process_control_benchmarks.bsm1.config import RecordedTemperature


def _series() -> jnp.ndarray:
    return jnp.asarray(wastewater_temperature(air_temperature_record("edmonton")))


def test_recorded_temperature_requires_whole_hourly_days() -> None:
    """A recorded series has complete 24-hour days for day-based episode offsets."""
    with pytest.raises(ValueError, match="whole days of hourly values"):
        RecordedTemperature(jnp.zeros((25,)))


@pytest.mark.parametrize("start_day", (-1, 3_653))
def test_recorded_temperature_rejects_start_day_outside_record(start_day: int) -> None:
    """A recorded episode starts within the bundled site's available days.

    Invalid day indices must not silently wrap to another weather date.
    """
    with pytest.raises(ValueError, match="start_day must be within"):
        RecordedTemperature(_series(), start_day=start_day)
