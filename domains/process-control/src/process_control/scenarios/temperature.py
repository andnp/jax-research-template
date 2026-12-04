"""Temperature scenarios for BSM1_LT, following Alex et al. (2008), LTH-IEA-7229, Secs. 2.6 and 6."""

from dataclasses import dataclass
from math import exp, isfinite

import jax
import jax.numpy as jnp
import numpy as np


def seasonal_temperature(time: jax.Array, phase: jax.Array, mean: float, amplitude: float, period: float) -> jax.Array:
    """Annual sinusoidal temperature in °C, following the BSM1_LT 364-day year."""
    return mean + amplitude * jnp.sin(2.0 * jnp.pi * (time / period + phase))


@dataclass(frozen=True)
class WastewaterTemperatureParams:
    """Shared settings for the seasonal ground lag and fast weather lag."""

    seasonal_time_constant_hours: float = 720.0
    fast_time_constant_hours: float = 6.0
    offset: float = 8.9
    seasonal_gain: float = 0.59
    weather_gain: float = 0.10
    insulation_width: float = 1.0
    floor: float = 5.0

    def __post_init__(self) -> None:
        values = (
            self.seasonal_time_constant_hours,
            self.fast_time_constant_hours,
            self.offset,
            self.seasonal_gain,
            self.weather_gain,
            self.insulation_width,
            self.floor,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("wastewater temperature parameters must be finite")
        if self.seasonal_time_constant_hours <= 0.0 or self.fast_time_constant_hours <= 0.0:
            raise ValueError("temperature time constants must be positive")
        if self.insulation_width <= 0.0:
            raise ValueError("insulation_width must be positive")


DEFAULT_WASTEWATER_TEMPERATURE_PARAMS = WastewaterTemperatureParams()


def wastewater_temperature(
    air: np.ndarray,
    params: WastewaterTemperatureParams = DEFAULT_WASTEWATER_TEMPERATURE_PARAMS,
) -> np.ndarray:
    """Combine a ground-buffered seasonal lag with a fast weather lag.

    Defaults are an assumption fitted to rough January/July influent targets: Edmonton 9.5/19, London 11.5/19,
    and Phoenix 17/28 °C.
    """
    values = np.asarray(air, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("air temperature must be a non-empty one-dimensional series")
    if not np.all(np.isfinite(values)):
        raise ValueError("air temperature must contain only finite values")

    seasonal_alpha = 1.0 - exp(-1.0 / params.seasonal_time_constant_hours)
    fast_alpha = 1.0 - exp(-1.0 / params.fast_time_constant_hours)
    first_year = min(values.size, 365 * 24)

    def lag(alpha: float) -> np.ndarray:
        result = np.empty_like(values)
        result[0] = np.mean(values[:first_year])
        for index in range(1, values.size):
            result[index] = result[index - 1] + alpha * (values[index] - result[index - 1])
        return result

    seasonal = lag(seasonal_alpha)
    fast = lag(fast_alpha)
    ground = params.insulation_width * np.logaddexp(0.0, seasonal / params.insulation_width)
    return np.maximum(
        params.floor,
        params.offset + params.seasonal_gain * ground + params.weather_gain * (fast - seasonal),
    )
