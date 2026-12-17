from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control_benchmarks.anaerobic_digester.config import AnaerobicDigesterConfig
from process_control_benchmarks.anaerobic_digester.environment import (
    _metrics,
    _reward,
    make_anaerobic_digester_environment,
)


def test_environment_reset_matches_the_seven_feature_contract() -> None:
    """Reset returns normalized legacy observations and two bounded actions."""
    environment = make_anaerobic_digester_environment()
    params = environment.default_params()
    observation, state = environment.reset(jax.random.PRNGKey(0), params)

    assert observation.shape == (7,)
    assert environment.action_space.shape == (2,)
    assert jnp.all(jnp.isfinite(observation))
    assert state.time_index == 0


def test_environment_decisions_continue_without_reset() -> None:
    """Keep the digester scenario clock advancing across consecutive decisions."""
    environment = make_anaerobic_digester_environment()
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)

    _, first_state, _, first_done, _ = environment.step(
        jax.random.PRNGKey(1), state, jnp.asarray((0.5, 0.5)), params
    )
    _, second_state, _, second_done, _ = environment.step(
        jax.random.PRNGKey(2), first_state, jnp.asarray((0.5, 0.5)), params
    )

    assert not bool(first_done) and not bool(second_done)
    assert second_state.scenario_state.scenario.step_count == 2


def test_reward_uses_ideal_process_values_and_realized_feed_flow() -> None:
    """Sensor noise cannot change reward, while realized feed flow changes heating cost."""
    config = AnaerobicDigesterConfig()
    environment = make_anaerobic_digester_environment(config)
    constants = environment.default_params().constants
    sensors = {
        "biogas_flow": jnp.asarray(2_000.0),
        "biogas_flow_ideal": jnp.asarray(2_000.0),
        "methane_fraction": jnp.asarray(0.7),
        "vfa": jnp.asarray(600.0),
        "vfa_ideal": jnp.asarray(600.0),
        "ph": jnp.asarray(7.0),
        "ph_ideal": jnp.asarray(7.0),
        "temperature": jnp.asarray(36.0),
        "feed_cod": jnp.asarray(30_000.0),
        "alkalinity": jnp.asarray(2_000.0),
        "feed_flow": jnp.asarray(400.0),
    }
    metrics = _metrics(sensors, environment.observation_space.dtype)
    changed_sensors = sensors | {
        "biogas_flow": jnp.asarray(4_000.0),
        "vfa": jnp.asarray(8_000.0),
        "ph": jnp.asarray(5.0),
        "feed_cod": jnp.asarray(50_000.0),
    }
    changed_measured_values = _metrics(changed_sensors, environment.observation_space.dtype)
    higher_feed_flow = replace(metrics, feed_flow=jnp.asarray(800.0))

    assert jnp.array_equal(_reward(metrics, constants), _reward(changed_measured_values, constants))
    assert _reward(higher_feed_flow, constants) < _reward(metrics, constants)
