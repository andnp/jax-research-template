"""Measure vmapped benchmark throughput with one independently keyed rollout per lane."""

import argparse
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, create_environment


@runtime_checkable
class _Space(Protocol):
    low: jax.Array
    high: jax.Array


@runtime_checkable
class _Environment(Protocol):
    action_space: _Space

    def default_params(self) -> object: ...

    def reset(self, key: jax.Array, params: object) -> tuple[jax.Array, object]: ...

    def step(
        self, key: jax.Array, state: object, action: jax.Array, params: object
    ) -> tuple[jax.Array, object, jax.Array, jax.Array, dict[str, jax.Array]]: ...


def measure(name: str, lanes: int, steps: int, repeats: int) -> tuple[float, float]:
    entry = next(entry for entry in BENCHMARK_REGISTRY if entry.name == name)
    with jax.enable_x64(entry.requires_x64):
        environment = create_environment(entry, {})
        if not isinstance(environment, _Environment):
            raise TypeError(f"{name} does not implement the benchmark environment protocol")
        params = environment.default_params()
        action = (jnp.asarray(environment.action_space.low) + jnp.asarray(environment.action_space.high)) / 2

        def episode(seed: jax.Array) -> jax.Array:
            root_key = jax.random.fold_in(jax.random.PRNGKey(0), seed)
            _, state = environment.reset(root_key, params)

            def advance(current: object, index: jax.Array) -> tuple[object, jax.Array]:
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(1), seed), index)
                _, next_state, reward, _, _ = environment.step(key, current, action, params)
                return next_state, reward

            return jax.lax.scan(advance, state, jnp.arange(steps))[1]

        rollout: Callable[[jax.Array], jax.Array] = jax.jit(jax.vmap(episode))
        keys = jnp.arange(lanes)
        start = time.perf_counter()
        jax.block_until_ready(rollout(keys))
        compile_s = time.perf_counter() - start
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            jax.block_until_ready(rollout(keys))
            timings.append(time.perf_counter() - start)
    return lanes * steps / min(timings), compile_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, nargs="+", default=[4, 256])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("names", nargs="*", default=[entry.name for entry in BENCHMARK_REGISTRY])
    args = parser.parse_args()
    for name in args.names:
        for lanes in args.lanes:
            rate, compile_s = measure(name, lanes, args.steps, args.repeats)
            print(f"{name:20s} lanes={lanes:3d} {rate:12.0f} env-steps/s compile {compile_s:6.1f}s")


if __name__ == "__main__":
    main()
