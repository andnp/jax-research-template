"""Report how far each benchmark's observations and rewards move as its integrator substeps shrink.

Every run shares the reset key, step keys and a seeded uniform-random action sequence, so sensor noise is drawn
identically and the gaps measure integration error alone. Gaps are maxima over the rollout against the finest
substep count, with the integration status reported so an unstable count shows up as failures, not as a gap.
Run from the package directory: `uv run python scripts/substep_convergence.py [names ...] [--steps 2000]`.
"""

import argparse
from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, create_environment

SUBSTEPS = (1, 2, 4, 8, 16, 64)


def rollout(environment: object, steps: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    params = environment.default_params()  # type: ignore[attr-defined]
    space = environment.action_space  # type: ignore[attr-defined]
    low, high = jnp.asarray(space.low), jnp.asarray(space.high)
    actions = low + (high - low) * jax.random.uniform(jax.random.PRNGKey(7), (steps, *low.shape))
    observation, state = environment.reset(jax.random.PRNGKey(0), params)  # type: ignore[attr-defined]

    def advance(current: object, values: tuple[jax.Array, jax.Array]) -> tuple[object, tuple[jax.Array, jax.Array, jax.Array]]:
        index, action = values
        next_observation, next_state, reward, _, info = environment.step(jax.random.fold_in(jax.random.PRNGKey(1), index), current, action, params)  # type: ignore[attr-defined]
        return next_state, (next_observation, reward, info["integration_status"])

    def run(initial: object) -> tuple[jax.Array, jax.Array, jax.Array]:
        return jax.lax.scan(advance, initial, (jnp.arange(steps), actions))[1]

    return jax.jit(run)(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("names", nargs="*", default=[entry.name for entry in BENCHMARK_REGISTRY])
    args = parser.parse_args()
    for name in args.names:
        entry = next(entry for entry in BENCHMARK_REGISTRY if entry.name == name)
        environment = create_environment(entry, {})
        runs = {count: rollout(replace(environment, model=replace(environment.model, substeps=count)), args.steps) for count in SUBSTEPS}  # type: ignore[attr-defined]
        reference_observation, reference_reward, _ = runs[SUBSTEPS[-1]]
        scale = jnp.maximum(jnp.max(jnp.abs(reference_observation), axis=0), 1e-12)
        print(f"{name}: current substeps {environment.model.substeps}")  # type: ignore[attr-defined]
        for count, (observation, reward, status) in runs.items():
            observation_gap = jnp.max(jnp.abs(observation - reference_observation) / scale)
            reward_gap = jnp.max(jnp.abs(reward - reference_reward))
            failures = {AdvanceStatus(int(code)).name: int(jnp.sum(status == code)) for code in jnp.unique(status) if code != AdvanceStatus.SUCCESS}
            print(f"  {count:3d} substeps  obs gap {float(observation_gap):9.2e} (relative)  reward gap {float(reward_gap):9.2e}  failed steps {failures or 'none'}")


if __name__ == "__main__":
    main()
