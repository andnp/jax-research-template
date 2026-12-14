"""Measure warm env-steps per second for each migrated benchmark under a vmapped scan.

Run from the package directory: `uv run python scripts/benchmark_env_throughput.py [--seeds 4] [--steps 1200]`.
Compile time is reported separately from the warm runs; the fastest of `--repeats` is reported, since on a
shared machine interference only ever slows a run down.
"""

import argparse
import time

import jax
import jax.numpy as jnp
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, create_environment


def _midpoint_action(environment: object) -> jax.Array:
    space = environment.action_space  # type: ignore[attr-defined]
    return (jnp.asarray(space.low) + jnp.asarray(space.high)) / 2.0


def measure(name: str, seeds: int, steps: int, repeats: int) -> tuple[float, float]:
    entry = next(entry for entry in BENCHMARK_REGISTRY if entry.name == name)
    environment = create_environment(entry, {})
    params = environment.default_params()  # type: ignore[attr-defined]
    action = _midpoint_action(environment)

    def episode(seed: jax.Array) -> jax.Array:
        _, state = environment.reset(jax.random.fold_in(jax.random.PRNGKey(0), seed), params)  # type: ignore[attr-defined]

        def advance(current: object, index: jax.Array) -> tuple[object, jax.Array]:
            _, next_state, reward, _, _ = environment.step(jax.random.fold_in(jax.random.PRNGKey(1), index), current, action, params)  # type: ignore[attr-defined]
            return next_state, reward

        return jax.lax.scan(advance, state, jnp.arange(steps))[1]

    rollout = jax.jit(jax.vmap(episode))
    keys = jnp.arange(seeds)
    start = time.perf_counter()
    jax.block_until_ready(rollout(keys))
    compile_s = time.perf_counter() - start
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(rollout(keys))
        timings.append(time.perf_counter() - start)
    return seeds * steps / min(timings), compile_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("names", nargs="*", default=[entry.name for entry in BENCHMARK_REGISTRY])
    args = parser.parse_args()
    for name in args.names:
        rate, compile_s = measure(name, args.seeds, args.steps, args.repeats)
        print(f"{name:20s} {rate:12.0f} env-steps/s   first call {compile_s:6.1f} s")


if __name__ == "__main__":
    main()
