"""Write the deterministic pre-Flowsheet chlorine trace fixture."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from process_control.benchmarks.chlorine import ChlorineBenchmarkConfig, direct_dosing, make_chlorine_benchmark


def main() -> None:
    config = ChlorineBenchmarkConfig(
        dosing=direct_dosing(ChlorineBenchmarkConfig()),
        flow_noise_std=0.0,
        flow_dropout_probability=0.0,
        residual_noise_std=0.0,
        residual_drift_std_per_sqrt_h=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )
    reset, step = make_chlorine_benchmark(config)
    reset_key = jax.random.PRNGKey(1729)
    step_key = jax.random.PRNGKey(2718)
    state, initial_observation = reset(reset_key)
    indices = jnp.arange(96)
    actions = jnp.where((indices >= 24) & (indices < 40), 7.0, 5.5)

    def advance(carry, values):
        current, index = carry
        action = values
        next_state, observation, reward, done, info = step(
            current,
            action,
            jax.random.fold_in(step_key, index),
        )
        row = jnp.stack(
            (
                observation[0],
                observation[1],
                observation[3],
                observation[2],
                info["outlet_residual"],
                reward,
                done.astype(jnp.float32),
            )
        )
        return (next_state, index + 1), row

    (_, _), trace = jax.jit(lambda initial: jax.lax.scan(advance, (initial, 0), actions))(state)
    fixture = {
        "legacy": "process_control.benchmarks.chlorine direct dose",
        "seed": 1729,
        "step_key_seed": 2718,
        "dt_hours": 0.25,
        "steps": 96,
        "actions_mg_per_l_as_cl2": actions.tolist(),
        "noise": {"flow": 0.0, "residual": 0.0, "demand": 0.0, "drift": 0.0, "dropout": 0.0},
        "columns": [
            "realized_dose",
            "measured_residual",
            "measured_flow",
            "target_residual",
            "outlet_residual",
            "reward",
            "done",
        ],
        "initial_observation": initial_observation.tolist(),
        "trace": trace.tolist(),
    }
    fixture_path = Path(__file__).parents[1] / "tests/fixtures/chlorine_legacy_noise_free.json"
    fixture_path.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
