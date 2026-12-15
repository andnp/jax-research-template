"""Report how far each benchmark's observations and rewards move with its integrator and substep count.

Every run shares the reset key, step keys and a seeded uniform-random action sequence, so sensor noise is drawn
identically and the gaps measure integration error alone. Gaps are maxima over the rollout against RK4 at the
finest substep count, with the integration status reported so an unstable count shows up as failures, not as a gap.
Run from the package directory: `uv run python scripts/substep_convergence.py [names ...] [--steps 2000]`.
"""

import argparse
import time
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, create_environment

CONFIGURATIONS = (
    *(("etdrk4", count) for count in (1, 2, 4, 6, 8, 12, 16, 32)),
    *(("rk4", count) for count in (1, 2, 4, 8, 16, 32, 64)),
)
REFERENCE_CONFIGURATIONS = (("etdrk4", 32), ("rk4", 64))


def rollout(environment: Any, steps: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    params = environment.default_params()
    space = environment.action_space
    low, high = jnp.asarray(space.low), jnp.asarray(space.high)
    actions = low + (high - low) * jax.random.uniform(jax.random.PRNGKey(7), (steps, *low.shape))
    observation, state = environment.reset(jax.random.PRNGKey(0), params)

    def advance(current: object, values: tuple[jax.Array, jax.Array]) -> tuple[object, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        index, action = values
        next_observation, next_state, reward, _, info = environment.step(jax.random.fold_in(jax.random.PRNGKey(1), index), current, action, params)
        return next_state, (next_observation, reward, info["integration_status"], info["n2o_n_kg"])

    def run(initial: object) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return jax.lax.scan(advance, initial, (jnp.arange(steps), actions))[1]

    return jax.jit(run)(state)


def _environment_model(environment: Any) -> Any:
    return environment.model


def _with_model(environment: Any, model: Any) -> Any:
    return replace(environment, model=model)


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("names", nargs="*", default=[entry.name for entry in BENCHMARK_REGISTRY])
    args = parser.parse_args()
    for name in args.names:
        if name == "bsm1_avn":
            from process_control_benchmarks.bsm1_avn.config import BSM1AvNConfig
            from process_control_benchmarks.bsm1_avn.environment import make_bsm1_avn_environment

            environment: Any = make_bsm1_avn_environment(BSM1AvNConfig(sensor_noise=False))
        else:
            entry = next(entry for entry in BENCHMARK_REGISTRY if entry.name == name)
            environment = create_environment(entry, {})
        model = _environment_model(environment)
        runs = {}
        costs = {}
        for integrator, count in CONFIGURATIONS:
            candidate = _with_model(environment, replace(model, integrator=integrator, substeps=count))
            start = time.perf_counter()
            result = rollout(candidate, args.steps)
            jax.block_until_ready(result)
            compile_seconds = time.perf_counter() - start
            start = time.perf_counter()
            jax.block_until_ready(rollout(candidate, args.steps))
            runtime_seconds = time.perf_counter() - start
            runs[(integrator, count)] = result
            costs[(integrator, count)] = (compile_seconds, runtime_seconds)
        reference_observation, reference_reward, _, reference_n2o = runs[REFERENCE_CONFIGURATIONS[0]]
        rk4_observation, rk4_reward, _, rk4_n2o = runs[REFERENCE_CONFIGURATIONS[1]]
        scale = jnp.maximum(jnp.max(jnp.abs(reference_observation), axis=0), 1e-12)
        print(f"{name}: current {model.integrator} with {model.substeps} substeps")
        for (integrator, count), (observation, reward, status, n2o) in runs.items():
            observation_gap = jnp.max(jnp.abs(observation - reference_observation) / scale)
            rk4_observation_gap = jnp.max(jnp.abs(observation - rk4_observation) / jnp.maximum(jnp.max(jnp.abs(rk4_observation), axis=0), 1e-12))
            reward_gap = jnp.max(jnp.abs(reward - reference_reward))
            rk4_reward_gap = jnp.max(jnp.abs(reward - rk4_reward))
            n2o_gap = jnp.abs(jnp.sum(n2o) - jnp.sum(reference_n2o))
            rk4_n2o_gap = jnp.abs(jnp.sum(n2o) - jnp.sum(rk4_n2o))
            failures = {AdvanceStatus(int(code)).name: int(jnp.sum(status == code)) for code in jnp.unique(status) if code != AdvanceStatus.SUCCESS}
            compile_seconds, runtime_seconds = costs[(integrator, count)]
            print(
                f"  {integrator:5s} {count:3d} substeps  ETD32 obs {float(observation_gap):9.2e} reward {float(reward_gap):9.2e} "
                f"N2O {float(n2o_gap):9.2e}; RK64 obs {float(rk4_observation_gap):9.2e} reward {float(rk4_reward_gap):9.2e} "
                f"N2O {float(rk4_n2o_gap):9.2e}; N2O total {float(jnp.sum(n2o)):9.3e}; "
                f"compile {compile_seconds:6.1f}s run {runtime_seconds:6.1f}s failed {failures or 'none'}"
            )


if __name__ == "__main__":
    main()
