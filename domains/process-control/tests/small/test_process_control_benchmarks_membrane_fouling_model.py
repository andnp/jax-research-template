"""Contracts for the bound membrane benchmark model."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.instrumentation import RampPumpParams
from process_control.model import Handle
from process_control.units.membrane import FLUX_INPUT
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.membrane_fouling.config import MembraneFoulingConfig
from process_control_benchmarks.membrane_fouling.environment import (
    MembraneEnvironmentScenario,
    make_membrane_fouling_environment,
)
from process_control_benchmarks.membrane_fouling.model import build_membrane_model
from process_control_benchmarks.membrane_fouling.scenario import (
    advance_scenario,
    default_scenario_params,
    initial_exogenous,
    initial_scenario_state,
)

FLUX_PUMP = f"membrane.{FLUX_INPUT}"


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
        {"flux": jax.numpy.asarray(0.03), "air_scour": jax.numpy.asarray(0.0), "backwash": jax.numpy.asarray(0.0)},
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


def test_normalized_flux_action_meets_demand_and_reports_permeate_quality() -> None:
    """Check normalized flux control and declared permeate quality.

    Maximum normalized flux produces the membrane's configured capacity.
    """
    config = MembraneFoulingConfig(tmp_noise_std=0.0, feed_tss_drift_scale=0.0)
    environment = make_membrane_fouling_environment(config)
    params = environment.default_params()
    flux_params = params.model_params.instruments[FLUX_PUMP]
    assert isinstance(flux_params, RampPumpParams)
    params = replace(
        params,
        model_params=replace(
            params.model_params,
            instruments={
                **params.model_params.instruments,
                FLUX_PUMP: replace(flux_params, ramp_rate=jnp.asarray(jnp.inf)),
            },
        ),
    )
    observation, state = environment.reset(jax.random.key(0), params)
    _, _, _, _, low_info = environment.step(jax.random.key(2), state, jnp.asarray([0.0, 0.0, 0.0]), params)

    next_observation, next_state, reward, done, info = environment.step(
        jax.random.key(1), state, jnp.asarray([1.5, 0.0, 0.0]), params
    )
    del next_state

    assert not bool(done)
    assert float(info["permeate_flow"]) == pytest.approx(config.flux_max * config.membrane.area)
    assert float(low_info["permeate_flow"]) == pytest.approx(config.flux_min * config.membrane.area)
    assert float(info["permeate_volume_m3"]) == pytest.approx(config.flux_max * config.membrane.area * config.dt_h)
    assert float(info["pumping_energy_kwh"]) > 0.0
    assert float(info["permeate_tss"]) == pytest.approx(
        config.feed_tss_mean * (1.0 - config.membrane.rejection), abs=1e-5
    )
    assert bool(jnp.isfinite(reward))
    assert bool(jnp.all((next_observation >= 0.0) & (next_observation <= 1.0)))
    assert observation.shape == (7,)
    assert float(observation[5]) == pytest.approx(config.demand_mean - config.demand_amplitude)


def test_production_shortfall_reduces_reward() -> None:
    """Check the reward responds to unmet demand.

    The low flux action leaves a larger demand shortfall than the high action.
    """
    config = MembraneFoulingConfig(tmp_noise_std=0.0, feed_tss_drift_scale=0.0)
    environment = make_membrane_fouling_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(2), params)

    _, _, low_reward, _, _ = environment.step(jax.random.key(3), state, jnp.asarray([0.0, 0.0, 0.0]), params)
    _, _, high_reward, _, _ = environment.step(jax.random.key(3), state, jnp.asarray([1.0, 0.0, 0.0]), params)
    _, _, scour_reward, _, _ = environment.step(jax.random.key(3), state, jnp.asarray([1.0, 1.0, 0.0]), params)

    assert float(high_reward) > float(low_reward)
    assert float(high_reward) > float(scour_reward)


def test_membrane_task_continues_across_diurnal_period() -> None:
    """Check a day boundary changes scenario phase without ending the task."""
    config = MembraneFoulingConfig(steps_per_day=1, tmp_noise_std=0.0, feed_tss_drift_scale=0.0)
    environment = make_membrane_fouling_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(4), params)

    for index in range(2):
        _, state, _, done, _ = environment.step(
            jax.random.fold_in(jax.random.key(5), index), state, jnp.asarray([0.5, 0.0, 0.0]), params
        )
        assert not bool(done)

    assert int(state.time_index) == 2


def test_backwash_reduces_operating_tmp_after_offline_production() -> None:
    """Check sustained filtration fouls the membrane and a timed wash recovers it.

    The cleaning event takes production offline before the following TMP falls.
    """
    membrane = replace(MembraneFoulingConfig().membrane, max_tmp=1e9, bw_duration=0.02)
    config = MembraneFoulingConfig(
        membrane=membrane,
        tmp_noise_std=0.0,
        tmp_target=7_000.0,
        feed_tss_drift_scale=0.0,
    )
    environment = make_membrane_fouling_environment(config)
    params = environment.default_params()
    _, state = environment.reset(jax.random.key(5), params)
    actions = jnp.asarray([[1.0, 0.0, 0.0]] * 20 + [[1.0, 0.0, 1.0]] + [[1.0, 0.0, 0.0]] * 2)

    def advance(current: EnvState[Handle, MembraneEnvironmentScenario], inputs: tuple[jax.Array, jax.Array]):
        action, step_key = inputs
        _, next_state, _, _, info = environment.step(step_key, current, action, params)
        return next_state, (
            info["tmp"],
            info["permeate_flow"],
            info["cip_remaining"],
            info["permeate_volume_m3"],
            info["pumping_energy_kwh"],
        )

    _, (tmp, flow, cip_remaining, volume, energy) = jax.lax.scan(
        advance, state, (actions, jax.random.split(jax.random.key(6), len(actions)))
    )

    assert float(tmp[19]) > float(tmp[23])
    assert float(flow[20]) == pytest.approx(0.0)
    assert float(volume[20]) == pytest.approx(0.0)
    assert float(energy[20]) == pytest.approx(0.0)
    assert float(flow[23]) > 0.0
    assert float(jnp.max(cip_remaining)) == pytest.approx(0.0)


def test_forced_cip_takes_unit_offline_then_production_resumes_at_lower_flux() -> None:
    """Check pressure-triggered CIP recovery and post-cleaning production.

    Lowering flux after the cleaning interval keeps operating TMP below the trip.
    """
    membrane = replace(
        MembraneFoulingConfig().membrane,
        max_tmp=10_000.0,
        forced_cip_duration=0.02,
    )
    config = MembraneFoulingConfig(
        membrane=membrane,
        tmp_noise_std=0.0,
        tmp_target=7_000.0,
        feed_tss_drift_scale=0.0,
    )
    environment = make_membrane_fouling_environment(config)
    params = environment.default_params()
    flux_params = params.model_params.instruments[FLUX_PUMP]
    assert isinstance(flux_params, RampPumpParams)
    params = replace(
        params,
        model_params=replace(
            params.model_params,
            instruments={
                **params.model_params.instruments,
                FLUX_PUMP: replace(flux_params, ramp_rate=jnp.asarray(jnp.inf)),
            },
        ),
    )
    _, state = environment.reset(jax.random.key(7), params)
    actions = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    def advance(current: EnvState[Handle, MembraneEnvironmentScenario], inputs: tuple[jax.Array, jax.Array]):
        action, step_key = inputs
        _, next_state, _, _, info = environment.step(step_key, current, action, params)
        return next_state, (
            info["cip_remaining"],
            info["permeate_flow"],
            info["permeate_volume_m3"],
            info["pumping_energy_kwh"],
        )

    _, (remaining, flow, volume, energy) = jax.lax.scan(
        advance,
        state,
        (actions, jax.random.split(jax.random.key(8), len(actions))),
    )

    assert float(remaining[0]) > 0.0
    assert float(flow[0]) == pytest.approx(0.0)
    assert float(volume[0]) == pytest.approx(0.0)
    assert float(energy[0]) == pytest.approx(0.0)
    assert float(flow[-1]) > 0.0
