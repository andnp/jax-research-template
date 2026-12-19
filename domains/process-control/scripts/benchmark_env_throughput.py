"""Measure vmapped benchmark throughput with one independently keyed rollout per lane."""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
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


def measure(name: str, lanes: int, steps: int, repeats: int) -> tuple[float, list[float]]:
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
    return compile_s, timings


@dataclass(frozen=True)
class Spread:
    min: float
    median: float
    max: float


@dataclass(frozen=True)
class Case:
    benchmark: str
    lanes: int
    steps: int
    compile_s: float
    wall_s: Spread
    steps_per_s: Spread


def summarize(name: str, lanes: int, steps: int, compile_s: float, timings: list[float]) -> Case:
    work = lanes * steps
    return Case(
        benchmark=name,
        lanes=lanes,
        steps=steps,
        compile_s=compile_s,
        wall_s=Spread(min(timings), statistics.median(timings), max(timings)),
        steps_per_s=Spread(work / max(timings), work / statistics.median(timings), work / min(timings)),
    )


def compare(before_path: Path, after_path: Path) -> None:
    before = {(row["benchmark"], row["lanes"]): row for row in json.loads(before_path.read_text())}
    after = {(row["benchmark"], row["lanes"]): row for row in json.loads(after_path.read_text())}
    print("ratio is B/A of medians; ranges are min..max env-steps/s")
    for key, a_row in before.items():
        if key not in after:
            continue
        a, b = a_row["steps_per_s"], after[key]["steps_per_s"]
        print(
            f"{key[0]:20s} lanes={key[1]:3d} A {a['median']:10.0f} [{a['min']:.0f}..{a['max']:.0f}]"
            f"  B {b['median']:10.0f} [{b['min']:.0f}..{b['max']:.0f}]  B/A {b['median'] / a['median']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", type=int, nargs="+", default=[4, 256])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path, help="write the per-case summaries to this file")
    parser.add_argument(
        "--compare", type=Path, nargs=2, metavar=("A_JSON", "B_JSON"), help="print the median ratio B/A of two --json files and run nothing"
    )
    parser.add_argument("names", nargs="*", default=[entry.name for entry in BENCHMARK_REGISTRY])
    args = parser.parse_args()
    if args.compare is not None:
        compare(*args.compare)
        return
    print("benchmark            lanes  wall_s min/median/max             env-steps/s min/median/max          compile")
    cases = []
    for name in args.names:
        for lanes in args.lanes:
            compile_s, timings = measure(name, lanes, args.steps, args.repeats)
            case = summarize(name, lanes, args.steps, compile_s, timings)
            cases.append(case)
            wall, rate = case.wall_s, case.steps_per_s
            print(
                f"{name:20s} lanes={lanes:3d} {wall.min:8.4f} {wall.median:8.4f} {wall.max:8.4f}"
                f"  {rate.min:10.0f} {rate.median:10.0f} {rate.max:10.0f}  {compile_s:6.1f}s"
            )
    if args.json is not None:
        args.json.write_text(json.dumps([asdict(case) for case in cases], indent=2) + "\n")


if __name__ == "__main__":
    main()
