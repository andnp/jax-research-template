"""Contracts for the bound membrane benchmark model."""

import jax
import pytest
from process_control_benchmarks.membrane_fouling.config import MembraneFoulingConfig
from process_control_benchmarks.membrane_fouling.model import build_membrane_model
from process_control_benchmarks.membrane_fouling.scenario import (
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)


def test_bound_model_exposes_membrane_stream_quality_and_cleaning_diagnostics() -> None:
    """Check the benchmark's declared membrane sensors.

    The model must expose permeate production and rejection through the SDK unit.
    """
    config = MembraneFoulingConfig(tmp_noise_std=0.0)
    model = build_membrane_model(config)
    params = model.default_params()
    exog = initial_exogenous(default_scenario_params(config))
    handle, sensors, status = model.init(jax.random.key(0), params, exog)

    next_handle, next_sensors, next_status = model.step(
        handle,
        {"flux": 0.03, "air_scour": 0.0, "backwash": 0.0},
        exog,
        jax.random.key(1),
        params,
    )
    del next_handle

    assert int(status.integration_status) == 0
    assert int(next_status.integration_status) == 0
    assert float(sensors["permeate_flow"]) == 0.0
    assert float(next_sensors["permeate_flow"]) == pytest.approx(3.0)
    assert float(next_sensors["permeate_tss"]) == pytest.approx(0.05, abs=1e-6)
    assert float(next_sensors["feed_tss"]) == pytest.approx(config.feed_tss_mean)
    assert float(next_sensors["cip_time"]) == 0.0


def test_scenario_preserves_the_diurnal_demand_trough_and_feed_bounds() -> None:
    """Check the scenario's diurnal trough and feed bounds.

    With no random drift, the first sample remains at the configured mean TSS.
    """
    config = MembraneFoulingConfig(feed_tss_drift_scale=0.0)
    params = default_scenario_params(config)
    result = advance_scenario(config, params, initial_scenario_state(), jax.random.key(4))

    assert float(result.demand) == pytest.approx(config.flux_max * config.membrane.area * (config.demand_mean - config.demand_amplitude))
    assert config.feed_tss_min <= float(result.feed_tss) <= config.feed_tss_max
