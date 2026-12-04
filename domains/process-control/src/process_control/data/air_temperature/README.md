# Hourly air-temperature records

The CSV files contain ERA5 hourly 2 m air temperature downloaded from the
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
The request uses the archive endpoint with `hourly=temperature_2m`, `models=era5`,
`timezone=GMT`, and dates `2015-01-01` through `2025-01-01`; output is trimmed to
the local-standard interval ending at 2024-12-31 23:00. Coordinates are
Edmonton (53.55, -113.49), London (51.51, -0.13), and Phoenix (33.45, -112.07).

Data are offered under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Attribution: **Weather data by Open-Meteo.com**.

ERA5 is described by Hersbach et al. (2020), “The ERA5 global reanalysis,”
*Quarterly Journal of the Royal Meteorological Society* 146(730), 1999–2049,
[doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803), produced through the
Copernicus Climate Change Service (C3S).

Values are converted from GMT to fixed local standard time (UTC−7 for Edmonton
and Phoenix; UTC+0 for London), without daylight-saving transitions. Leading
leading GMT hours are dropped or trailing hours are trimmed so the records span
local midnight on 2015-01-01 through local 23:00 on 2024-12-31 (3653 whole days).
Each row contains one temperature in °C rounded to 0.1 °C; there is no header.
