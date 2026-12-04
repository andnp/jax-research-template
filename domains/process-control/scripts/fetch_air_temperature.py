"""Fetch and validate the bundled Open-Meteo ERA5 temperature records."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

API_URL = "https://archive-api.open-meteo.com/v1/archive"
START = datetime(2015, 1, 1)
END = datetime(2025, 1, 1)
RECORD_HOURS = 3653 * 24
OUTPUT = Path(__file__).parents[1] / "src" / "process_control" / "data" / "air_temperature"
SITES = {
    "edmonton": (53.55, -113.49, -7),
    "london": (51.51, -0.13, 0),
    "phoenix": (33.45, -112.07, -7),
}


def fetch(site: str, latitude: float, longitude: float, utc_offset: int) -> np.ndarray:
    params = urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": START.date().isoformat(),
            "end_date": END.date().isoformat(),
            "hourly": "temperature_2m",
            "models": "era5",
            "timezone": "GMT",
        }
    )
    request = Request(
        f"{API_URL}?{params}",
        headers={"User-Agent": "Mozilla/5.0 (compatible; research-core/1.0)"},
    )
    with urlopen(request, timeout=120) as response:
        payload = json.load(response)
    times = [datetime.fromisoformat(value).replace(tzinfo=timezone.utc) for value in payload["hourly"]["time"]]
    temperatures = np.asarray(payload["hourly"]["temperature_2m"], dtype=np.float64)
    if len(times) != temperatures.size:
        raise ValueError(f"{site}: API returned mismatched timestamp and temperature lengths")

    local_zone = timezone(timedelta(hours=utc_offset))
    local_times = [value.astimezone(local_zone).replace(tzinfo=None) for value in times]
    first = next((index for index, value in enumerate(local_times) if value == START), None)
    if first is None:
        raise ValueError(f"{site}: API response contains no local midnight at {START}")
    local_times = local_times[first : first + RECORD_HOURS]
    temperatures = temperatures[first : first + RECORD_HOURS]
    if not local_times or local_times[0] != START:
        raise ValueError(f"{site}: first record is not local midnight at {START}")
    if len(local_times) != RECORD_HOURS or len(local_times) % 24 != 0:
        raise ValueError(f"{site}: expected {RECORD_HOURS} hours, got {len(local_times)}")
    if any(
        right - left != timedelta(hours=1)
        for left, right in zip(local_times[:-1], local_times[1:], strict=True)
    ):
        raise ValueError(f"{site}: local-standard timestamps contain a gap or duplicate")
    if not np.all(np.isfinite(temperatures)):
        raise ValueError(f"{site}: temperature record contains missing or non-finite values")
    return np.round(temperatures, 1)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for site, (latitude, longitude, utc_offset) in SITES.items():
        values = fetch(site, latitude, longitude, utc_offset)
        np.savetxt(OUTPUT / f"{site}.csv", values, fmt="%.1f")
        print(f"{site}: {values.size} hourly values, {values.min():.1f} to {values.max():.1f} °C")


if __name__ == "__main__":
    main()
