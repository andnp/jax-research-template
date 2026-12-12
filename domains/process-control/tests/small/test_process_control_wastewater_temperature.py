import numpy as np
import pytest
from process_control.scenarios.temperature import WastewaterTemperatureParams, wastewater_temperature


def test_wastewater_temperature_preserves_constant_input() -> None:
    """A constant air signal reaches the ground-buffered equilibrium.

    The fast-minus-seasonal weather correction vanishes at equilibrium.
    """
    result = wastewater_temperature(np.full(48, 12.0))

    assert np.allclose(result, 8.9 + 0.59 * np.logaddexp(0.0, 12.0))


def test_wastewater_temperature_damps_daily_air_variation() -> None:
    """A daily air cycle is damped below half a degree after warm-up.

    The final week avoids measuring the initial-condition transient.
    """
    hours = np.arange(365 * 24)
    air = 15.0 + 5.0 * np.sin(2.0 * np.pi * hours / 24.0)
    result = wastewater_temperature(air)

    daily_deviation = result[-7 * 24 :] - (8.9 + 0.59 * 15.0)
    assert np.max(np.abs(daily_deviation)) <= 0.5


def test_wastewater_temperature_passes_the_annual_cycle() -> None:
    """The slow seasonal lag carries most of the annual temperature cycle.

    The second year measures seasonal response after initialization without floor clipping.
    """
    hours = np.arange(3 * 365 * 24)
    air = 15.0 + 10.0 * np.sin(2.0 * np.pi * hours / (365 * 24))
    result = wastewater_temperature(air, WastewaterTemperatureParams(floor=0.0))
    second_year = result[365 * 24 : 2 * 365 * 24]
    output_amplitude = (np.max(second_year) - np.min(second_year)) / 2.0

    assert np.isclose(output_amplitude, 5.3, rtol=0.08)


def test_wastewater_temperature_applies_the_floor() -> None:
    """A sharp cold snap cannot drive estimated wastewater below the floor.

    The fast weather lag drops below the slowly changing ground term.
    """
    air = np.concatenate((np.full(24, 20.0), np.full(48, -100.0)))
    result = wastewater_temperature(air)

    assert np.allclose(result[-1], 5.0)


@pytest.mark.parametrize(
    "parameters",
    (
        {"seasonal_time_constant_hours": 0.0},
        {"fast_time_constant_hours": 0.0},
        {"insulation_width": 0.0},
        {"weather_gain": float("nan")},
    ),
)
def test_wastewater_temperature_params_reject_invalid_values(parameters: dict[str, float]) -> None:
    """Invalid values fail while creating the shared conversion settings.

    The function can then assume valid positive time scales and width.
    """
    with pytest.raises(ValueError):
        WastewaterTemperatureParams(**parameters)
