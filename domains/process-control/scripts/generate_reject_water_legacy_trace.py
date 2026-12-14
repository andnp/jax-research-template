"""Write the deterministic pre-Flowsheet reject-water trace fixture."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from process_control.benchmarks.reject_water import RejectWaterBenchState, RejectWaterConfig, make_reject_water_benchmark

STEPS = 600


def main() -> None:
    config = RejectWaterConfig(nh4_noise_std=0.0, drift_scale=0.0)
    reset, step = make_reject_water_benchmark(config)
    reset_key = jax.random.PRNGKey(1729)
    step_key = jax.random.PRNGKey(2718)
    state, initial_observation = reset(reset_key)
    indices = jnp.arange(STEPS)
    actions = jnp.select(
        (indices < 150, indices < 300, indices < 450),
        (jnp.full(STEPS, 0.25), jnp.full(STEPS, 1.0), jnp.zeros(STEPS)),
        jnp.full(STEPS, 0.5),
    )

    def advance(carry: tuple[RejectWaterBenchState, jax.Array], action: jax.Array) -> tuple[tuple[RejectWaterBenchState, jax.Array], jax.Array]:
        current, index = carry
        next_state, observation, reward, done, info = step(
            current,
            jnp.atleast_1d(action),
            jax.random.fold_in(step_key, index),
        )
        row = jnp.concatenate(
            (
                observation,
                jnp.stack(
                    (
                        info["main_nh4"],
                        info["q_reject"],
                        info["tank_volume"],
                        info["overflow"],
                        info["q_main"],
                        reward,
                        done.astype(jnp.float32),
                    )
                ),
            )
        )
        return (next_state, index + 1), row

    def rollout(initial: RejectWaterBenchState) -> tuple[tuple[RejectWaterBenchState, jax.Array], jax.Array]:
        return jax.lax.scan(advance, (initial, jnp.asarray(0)), actions)

    (_, _), trace = jax.jit(rollout)(state)
    fixture = {
        "legacy": "process_control.benchmarks.reject_water open reject fraction",
        "seed": 1729,
        "step_key_seed": 2718,
        "dt_hours": config.dt,
        "steps": STEPS,
        "actions_reject_fraction": actions.tolist(),
        "noise": {"nh4": 0.0, "drift": 0.0},
        "columns": [
            "obs_nh4_over_10",
            "obs_tank_fraction",
            "obs_time_of_day",
            "obs_flow_ratio",
            "obs_reject_fraction",
            "obs_flow_change",
            "main_nh4",
            "q_reject",
            "tank_volume",
            "overflow_m3",
            "q_main",
            "reward",
            "done",
        ],
        "initial_observation": initial_observation.tolist(),
        "trace": trace.tolist(),
    }
    fixture_path = Path(__file__).parents[1] / "tests/fixtures/reject_water_legacy_noise_free.json"
    fixture_path.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
