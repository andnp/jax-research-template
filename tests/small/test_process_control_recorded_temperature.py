import pytest
from process_control.benchmarks.bsm1 import RecordedTemperature


def test_recorded_temperature_rejects_unknown_site() -> None:
    """Recorded temperature accepts only sites with bundled weather files.

    A misspelled site must fail during configuration, before benchmark assembly.
    """
    with pytest.raises(ValueError, match="unknown air-temperature site"):
        RecordedTemperature("reykjavik")


@pytest.mark.parametrize("start_day", (-1, 3_653))
def test_recorded_temperature_rejects_start_day_outside_record(start_day: int) -> None:
    """A recorded episode starts within the bundled site's available days.

    Invalid day indices must not silently wrap to another weather date.
    """
    with pytest.raises(ValueError, match="start_day must be in"):
        RecordedTemperature("edmonton", start_day=start_day)
