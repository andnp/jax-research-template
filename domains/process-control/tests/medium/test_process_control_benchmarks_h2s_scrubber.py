from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest
from process_control.controllers.loop_mode import LoopModeCodes
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle, Params, StepStatus
from process_control_benchmarks.environment import EnvParams
from process_control_benchmarks.h2s_scrubber.config import H2SScrubberConfig
from process_control_benchmarks.h2s_scrubber.environment import (
    H2SScrubberEnvironment,
    _reward,
    make_h2s_scrubber_environment,
)
from process_control_benchmarks.h2s_scrubber.scenario import advance_scenario, initial_exogenous


class CompiledScrubber(NamedTuple):
    config: H2SScrubberConfig
    environment: H2SScrubberEnvironment
    params: EnvParams[Params, None]
    step: Callable[
        [Handle, Mapping[str, jax.Array], Mapping[str, object], jax.Array, Params],
        tuple[Handle, dict[str, jax.Array], StepStatus],
    ]


@pytest.fixture(scope="module")
def compiled_scrubber() -> CompiledScrubber:
    """Build one environment and compiled bound step for H2S interaction tests."""
    base = H2SScrubberConfig(loop_modes=LoopModeCodes(remote=32, local=16, manual=(8, 4, 2, 0)))
    config = replace(base, bleach=replace(base.bleach, stop_rpm=1.0))
    environment = make_h2s_scrubber_environment(config)
    params = environment.default_params()
    return CompiledScrubber(config, environment, params, jax.jit(environment.model.step))


def test_bound_scrubber_integrates_cost_accumulators_under_jit(compiled_scrubber: CompiledScrubber):
    """A compiled five-minute plant step advances the identified scrubber.

    Reported chemical, water, and energy totals must increase during the advance.
    """
    config = compiled_scrubber.config
    model = compiled_scrubber.environment.model
    params = compiled_scrubber.params.model_params
    exogenous = initial_exogenous(config) | {
        "bleach_mode": jnp.asarray(config.loop_modes.manual[0]),
        "bleach_manual_output": jnp.asarray(5.0),
    }
    key = jax.random.key(41)
    handle, _, initial_status = model.init(key, params, exogenous)
    assert initial_status.integration_status == AdvanceStatus.SUCCESS
    _, sensors, status = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        exogenous,
        jax.random.fold_in(key, 1),
        params,
    )

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert jnp.isfinite(sensors["outlet_h2s"])
    assert sensors["caustic_volume_total"] > 0.0
    assert sensors["bleach_volume_total"] > 0.0
    assert sensors["makeup_volume_total"] > 0.0
    assert sensors["energy_total"] > 0.0

    stopped_exogenous = exogenous | {"bleach_manual_output": jnp.asarray(0.8)}
    handle, stopped_sensors, _ = compiled_scrubber.step(
        handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        stopped_exogenous,
        jax.random.fold_in(key, 2),
        params,
    )
    assert stopped_sensors["bleach_pump"] == 0.0
    assert stopped_sensors["bleach_flow"] == 0.0

    _, environment_state = compiled_scrubber.environment.reset(jax.random.fold_in(key, 3), compiled_scrubber.params)
    _, inactive_exogenous = advance_scenario(
        config,
        environment_state.scenario_state.scenario,
        jax.random.fold_in(key, 4),
    )
    inactive_exogenous["bleach_active"] = jnp.asarray(0.0)
    _, inactive_sensors, inactive_status = compiled_scrubber.step(
        environment_state.handle,
        {
            "ph_setpoint": jnp.asarray(config.caustic.setpoint.default),
            "orp_setpoint": jnp.asarray(config.bleach.setpoint.default),
            "makeup_setpoint": jnp.asarray(config.makeup.setpoint.default),
        },
        inactive_exogenous,
        jax.random.fold_in(key, 5),
        params,
    )
    assert inactive_status.integration_status == AdvanceStatus.SUCCESS
    assert inactive_sensors["bleach_pump"] == 0.0
    assert inactive_sensors["bleach_flow"] == 0.0


def test_reward_charges_each_held_flow_for_one_advance() -> None:
    """The reward prices realized rates over the held five-minute advance."""
    config = H2SScrubberConfig()
    sensors = {
        "caustic_flow": jnp.asarray(10.0),
        "bleach_flow": jnp.asarray(4.0),
        "makeup_flow": jnp.asarray(2.0),
        "inlet_h2s": jnp.asarray(50.0),
        "removal": jnp.asarray(1.0),
    }

    reward = _reward(sensors, config)
    expected_cost = config.dt * (
        10.0 * config.costs.caustic_per_l
        + 4.0 * config.costs.bleach_per_l
        + 2.0 * 60.0 * config.costs.makeup_per_l
    )

    assert jnp.allclose(reward, -config.costs.weight * expected_cost)
