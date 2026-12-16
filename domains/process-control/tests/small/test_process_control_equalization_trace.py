import json
from pathlib import Path

import jax
import jax.numpy as jnp
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.equalization_tank import (
    EqualizationScenarioState,
    EqualizationTankConfig,
    make_equalization_environment,
)


def test_equalization_noise_free_trace_matches_legacy_reference() -> None:
    """Compare the migrated environment with the 96-interval legacy trace.

    Seed 0 and the repeating outlet sequence isolate the bound-model migration from sensor and
    source noise. Tolerances cover float32 volume accumulation, sub-ulp source flow rounding, and
    the sensor-based reward replacing the legacy true-level reward. The fixture avoids retaining
    the deleted implementation.
    """
    fixture_path = Path(__file__).parents[1] / "fixtures" / "equalization_tank_noise_free.json"
    trace = json.loads(fixture_path.read_text())
    env = make_equalization_environment(
        EqualizationTankConfig(
            level_noise_std=0.0,
            demand_noise_std=0.0,
            drift_scale=0.0,
            episode_intervals=200,
        )
    )
    params = env.default_params()
    _, state = env.reset(jax.random.PRNGKey(trace["reset_seed"]), params)
    expected_sensors = {
        name: jnp.asarray([step["sensors"][name] for step in trace["steps"]])
        for name in (
            "true_level",
            "measured_level",
            "inlet_flow",
            "realized_outlet",
            "overflow_flow",
            "unmet_outlet_flow",
        )
    }
    expected_reward = jnp.asarray([step["reward"] for step in trace["steps"]])
    expected_observation = jnp.asarray([step["observation"] for step in trace["steps"]])
    actions = jnp.asarray([[step["action"]] for step in trace["steps"]])
    keys = jax.vmap(jax.random.PRNGKey)(
        jnp.arange(trace["step_seed_start"], trace["step_seed_start"] + len(trace["steps"]))
    )

    def scan_step(
        carry: EnvState[Handle, EqualizationScenarioState],
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[
        EnvState[Handle, EqualizationScenarioState],
        tuple[dict[str, jax.Array], jax.Array, jax.Array, tuple[jax.Array, ...]],
    ]:
        key, action = inputs
        observation, next_state, reward, done, info = env.step(key, carry, action, params)
        sensors = {name: info[name] for name in expected_sensors}
        status = (info["integration_status"], info["plant_valid"], info["held_last_good"], done)
        return next_state, (sensors, observation, reward, status)

    def scan_rollout(initial: EnvState[Handle, EqualizationScenarioState]):
        return jax.lax.scan(scan_step, initial, (keys, actions))

    _, (actual_sensors, actual_observation, actual_reward, statuses) = jax.jit(scan_rollout)(state)
    tolerances = {
        "true_level": 2e-5,
        "measured_level": 2e-5,
        "inlet_flow": 1e-6,
        "realized_outlet": 1e-7,
        "overflow_flow": 1e-7,
        "unmet_outlet_flow": 1e-7,
        "reward": 1e-2,
        "observation": 3e-6,
    }
    differences = {
        **{name: jnp.abs(actual_sensors[name] - expected) for name, expected in expected_sensors.items()},
        "reward": jnp.abs(actual_reward - expected_reward),
        "observation": jnp.abs(actual_observation - expected_observation),
    }
    print("signal max_abs max_rel tolerance")
    for name, difference in differences.items():
        expected = (
            expected_reward
            if name == "reward"
            else expected_observation
            if name == "observation"
            else expected_sensors[name]
        )
        max_abs = jnp.max(difference)
        max_rel = jnp.max(difference / jnp.maximum(jnp.abs(expected), 1e-12))
        print(f"{name} {float(max_abs):.9g} {float(max_rel):.9g} {tolerances[name]:.1e}")
    for name, difference in differences.items():
        max_abs = jnp.max(difference)
        if name == "inlet_flow":
            assert jnp.allclose(actual_sensors[name], expected_sensors[name], rtol=tolerances[name], atol=0.0)
        else:
            assert max_abs <= tolerances[name]
    integration_status, plant_valid, held_last_good, done = statuses
    assert jnp.all(integration_status == 0)
    assert jnp.all(plant_valid)
    assert not jnp.any(held_last_good)
    assert not jnp.any(done)
