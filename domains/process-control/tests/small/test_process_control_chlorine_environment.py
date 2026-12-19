from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.actuators.ramp_limited import RampLimitedActuatorState
from process_control_benchmarks.chlorine.config import ChlorineBenchmarkConfig
from process_control_benchmarks.chlorine.environment import make_chlorine_environment


def test_chlorine_direct_action_shape_and_bounds() -> None:
    """Keep the dose action scalar-shaped and clipped to the declared pump range."""
    environment = make_chlorine_environment(ChlorineBenchmarkConfig(residual_noise_std=0.0, flow_noise_std=0.0))
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)

    _, next_state, _, done, info = environment.step(jax.random.PRNGKey(1), state, jnp.asarray([20.0]), params)

    assert not bool(done)
    assert info["realized_dose"] <= environment.config.pump_max_dose
    actuator_state = environment.model.inspect(next_state.handle)["actuator.segment_0.dose.state"].value
    assert isinstance(actuator_state, RampLimitedActuatorState)
    assert actuator_state.current_output <= environment.config.pump_max_dose


def test_chlorine_step_continues_across_decisions() -> None:
    """Keep the same scenario and advance its process clock after every decision."""
    environment = make_chlorine_environment(ChlorineBenchmarkConfig(residual_noise_std=0.0, flow_noise_std=0.0))
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)
    action = jnp.asarray((5.0,))

    _, first_state, _, first_done, _ = environment.step(jax.random.PRNGKey(1), state, action, params)
    _, second_state, _, second_done, _ = environment.step(jax.random.PRNGKey(2), first_state, action, params)

    assert not bool(first_done) and not bool(second_done)
    assert second_state.scenario_state.step_count == 2 * environment.config.decision_intervals


def test_chlorine_tracking_reward_uses_the_declared_residual_sensor() -> None:
    """Score the same end-of-interval residual observation that is returned to the agent."""
    config = ChlorineBenchmarkConfig(residual_noise_std=0.0, flow_noise_std=0.0)
    environment = make_chlorine_environment(config)
    params = environment.default_params()
    _observation, state = environment.reset(jax.random.PRNGKey(0), params)

    observation, _state, reward, _done, info = environment.step(
        jax.random.PRNGKey(1), state, jnp.asarray((5.0,)), params
    )

    assert jnp.allclose(info["measured_residual"], observation[1] * 16.0)
    assert jnp.allclose(reward, -(info["measured_residual"] - config.target_residual) ** 2)


def test_chlorine_scenario_randomization_uses_env_params() -> None:
    """Use randomized scenario parameters from EnvParams without rebuilding the bound model."""
    config = ChlorineBenchmarkConfig(
        flow_noise_std=0.0,
        flow_bias=0.0,
        flow_dropout_probability=0.0,
        residual_noise_std=0.0,
        residual_drift_std_per_sqrt_h=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    environment = make_chlorine_environment(config)
    params = environment.default_params()
    scenario_params = replace(
        params.scenario_params,
        mean_flow=jnp.asarray(60.0),
        diurnal_amplitude=jnp.asarray(0.0),
        min_flow=jnp.asarray(60.0),
        max_flow=jnp.asarray(60.0),
    )
    params = replace(params, scenario_params=scenario_params)
    _, state = environment.reset(jax.random.PRNGKey(0), params)

    _, _, _, _, info = environment.step(jax.random.PRNGKey(1), state, jnp.asarray((5.0,)), params)

    assert info["measured_flow"] == 60.0
