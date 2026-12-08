"""Bundled hourly ERA5 air-temperature records from Open-Meteo."""

from datetime import date
from functools import cache
from importlib.resources import files

import numpy as np

AIR_TEMPERATURE_SITES = ("edmonton", "london", "phoenix")
AIR_TEMPERATURE_RECORD_START_DATE = date(2015, 1, 1)


@cache
def air_temperature_record(site: str) -> np.ndarray:
    """Load a site's hourly air-temperature record in local standard time, °C."""
    if site not in AIR_TEMPERATURE_SITES:
        raise ValueError(f"unknown air-temperature site {site!r}; choose from {AIR_TEMPERATURE_SITES}")
    resource = files("process_control") / "data" / "air_temperature" / f"{site}.csv"
    with resource.open() as handle:
        return np.loadtxt(handle, dtype=np.float64)
