import numpy as np
import pytest
from process_control.feeds.air_temperature import AIR_TEMPERATURE_SITES, air_temperature_record


def test_packaged_air_temperature_records_are_hourly_and_finite() -> None:
    """Each bundled site record has finite hourly temperatures.

    The rows cover the available local-standard-time hours for the full period.
    """
    assert AIR_TEMPERATURE_SITES == ("edmonton", "london", "phoenix")
    for site in AIR_TEMPERATURE_SITES:
        record = air_temperature_record(site)

        assert record.ndim == 1
        assert record.size == 3_653 * 24
        assert np.isfinite(record).all()


def test_air_temperature_record_rejects_unknown_site() -> None:
    """The feed loader rejects sites without a bundled record.

    Only the three records shipped with the package are valid.
    """
    with pytest.raises(ValueError, match="unknown air-temperature site"):
        air_temperature_record("reykjavik")
