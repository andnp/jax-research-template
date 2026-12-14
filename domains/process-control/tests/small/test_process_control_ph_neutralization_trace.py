import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.ph_neutralization.config import PhNeutralizationConfig
from process_control_benchmarks.ph_neutralization.environment import make_ph_neutralization_environment
from process_control_benchmarks.ph_neutralization.scenario import PhScenarioState


class TestLegacyTraceComparison:
    def test_noise_free_trace_reports_bounded_synthetic_migration_changes(self, STEADY: PhNeutralizationConfig) -> None:
        """
        Compare named sensors with the committed 24-step trace from the synthetic legacy benchmark.
        """
        fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "ph_neutralization_noise_free.json"
        fixture = json.loads(fixture_path.read_text())
        environment = make_ph_neutralization_environment(STEADY)
        params = environment.default_params()
        _, state = environment.reset(jax.random.PRNGKey(fixture["reset_seed"]), params)
        action = jnp.asarray(fixture["action"])
        keys = jax.vmap(jax.random.PRNGKey)(
            jnp.arange(fixture["step_seed_start"], fixture["step_seed_start"] + len(fixture["steps"]))
        )

        def transition(
            current_state: EnvState[Handle, PhScenarioState], key: jax.Array
        ) -> tuple[EnvState[Handle, PhScenarioState], tuple[dict[str, jax.Array], jax.Array, jax.Array]]:
            _, next_state, reward, done, info = environment.step(key, current_state, action, params)
            return next_state, (info, reward, done)

        def scan(carry: EnvState[Handle, PhScenarioState], rngs: jax.Array):
            return jax.lax.scan(transition, carry, rngs)

        _, (info, actual_rewards, actual_done) = jax.jit(scan)(state, keys)
        measured = {
            "ph_1": info["measured_ph_1"],
            "ph_2": info["measured_ph_2"],
            "flow": info["flow"],
            "pump_1": info["realized_dose"][:, 0],
            "pump_2": info["realized_dose"][:, 1],
        }

        differences: dict[str, tuple[float, float]] = {}
        for name, values in measured.items():
            actual = values
            expected = jnp.asarray([row["sensors"][name] for row in fixture["steps"]])
            absolute = jnp.abs(actual - expected)
            relative = absolute / jnp.maximum(jnp.abs(expected), 1e-6)
            differences[name] = (float(jnp.max(absolute)), float(jnp.max(relative)))
        expected_rewards = jnp.asarray([row["reward"] for row in fixture["steps"]])
        reward_delta = jnp.abs(actual_rewards - expected_rewards)
        expected_done = jnp.asarray([row["done"] for row in fixture["steps"]])
        status_mismatches = int(jnp.sum(actual_done != expected_done))
        sensor_limits = {
            # Stage one matches to the float32 resolution of the pH scale (8 <= pH < 16).
            "ph_1": float(np.spacing(np.float32(8.0))),
            "ph_2": 0.069,
            "flow": 0.0,
            "pump_1": 1e-7,
            "pump_2": 1e-7,
        }
        print(
            "sensor max_abs/max_rel:",
            differences,
            "reward max_abs:",
            float(jnp.max(reward_delta)),
            "status mismatches:",
            status_mismatches,
        )
        assert all(differences[name][0] <= limit for name, limit in sensor_limits.items())
        assert float(jnp.max(reward_delta)) <= 0.12
        assert status_mismatches == 0
        assert all(jnp.all(jnp.isfinite(values)) for values in measured.values())
