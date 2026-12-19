"""Capture per-step benchmark trajectories and compare two captures path by path."""

import argparse
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from process_control_benchmarks.registry import BENCHMARK_REGISTRY, BenchmarkEntry, create_environment

SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_NAME = "manifest.json"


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


def capture_benchmark(entry: BenchmarkEntry, lanes: int, steps: int, seed: int) -> dict[str, np.ndarray]:
    """Roll out random in-bounds actions per lane and return every leaf keyed by its path."""
    with jax.enable_x64(entry.requires_x64):
        environment = create_environment(entry, {})
        if not isinstance(environment, _Environment):
            raise TypeError(f"{entry.name} does not implement the benchmark environment protocol")
        params = environment.default_params()
        low = jnp.asarray(environment.action_space.low)
        high = jnp.asarray(environment.action_space.high)
        dtype = jnp.result_type(low, jnp.float32)

        def episode(lane_key: jax.Array) -> dict[str, object]:
            reset_key, step_root = jax.random.split(lane_key)
            _, state = environment.reset(reset_key, params)

            def advance(current: object, index: jax.Array) -> tuple[object, dict[str, object]]:
                action_key, step_key = jax.random.split(jax.random.fold_in(step_root, index))
                action = jax.random.uniform(action_key, low.shape, dtype, minval=low, maxval=high)
                observation, next_state, reward, done, info = environment.step(step_key, current, action, params)
                record = {"observation": observation, "state": next_state, "reward": reward, "done": done, "info": info}
                return next_state, record

            return jax.lax.scan(advance, state, jnp.arange(steps))[1]

        def lane_key(lane: jax.Array) -> jax.Array:
            return jax.random.fold_in(jax.random.PRNGKey(seed), lane)

        trajectory = jax.block_until_ready(jax.jit(jax.vmap(episode))(jax.vmap(lane_key)(jnp.arange(lanes))))
        leaves, _ = jax.tree_util.tree_flatten_with_path(trajectory)
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}


def write_capture(path: Path, leaves: dict[str, np.ndarray]) -> None:
    """Store the path list as arr_0 and each leaf as arr_{i + 1}, in the same order."""
    np.savez(path, np.array(list(leaves)), *leaves.values())


def git_state() -> tuple[str, bool]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=SCRIPT_DIR, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=SCRIPT_DIR, capture_output=True, text=True, check=True
    ).stdout
    return head, bool(status.strip())


def capture(out: Path, names: list[str], lanes: int, steps: int, seed: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    head, dirty = git_state()
    benchmarks: dict[str, dict[str, object]] = {}
    for name in names:
        entry = next(entry for entry in BENCHMARK_REGISTRY if entry.name == name)
        archive = out / f"{name}.npz"
        record: dict[str, object] = {"requires_x64": entry.requires_x64}
        try:
            leaves = capture_benchmark(entry, lanes, steps, seed)
        except Exception as error:
            archive.unlink(missing_ok=True)
            record |= {"status": "error", "error": f"{type(error).__name__}: {error}"}
            print(f"{name:20s} error  {record['error']}")
        else:
            write_capture(archive, leaves)
            record |= {"status": "ok", "file": archive.name, "leaves": len(leaves)}
            print(f"{name:20s} ok     leaves={len(leaves)}")
        benchmarks[name] = record
    manifest = {"git_head": head, "git_dirty": dirty, "lanes": lanes, "steps": steps, "seed": seed, "benchmarks": benchmarks}
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return 0 if all(record["status"] == "ok" for record in benchmarks.values()) else 1


@dataclass(frozen=True)
class PathResult:
    path: str
    status: str
    max_abs: float | None = None
    max_rel: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class BenchmarkComparison:
    name: str
    error: str | None
    passed: bool
    paths: tuple[PathResult, ...]
    added: tuple[str, ...]

    def count(self, *statuses: str) -> int:
        return sum(result.status in statuses for result in self.paths)


def compare_leaf(path: str, before: np.ndarray, after: np.ndarray | None) -> PathResult:
    if after is None:
        return PathResult(path, "missing")
    if before.shape != after.shape or before.dtype != after.dtype:
        return PathResult(path, "changed", detail=f"{before.dtype}{before.shape} -> {after.dtype}{after.shape}")
    if before.tobytes() == after.tobytes():
        return PathResult(path, "equal")
    left = before.astype(np.float64)
    right = after.astype(np.float64)
    both_nan = np.isnan(left) & np.isnan(right)
    absolute = np.where(both_nan, 0.0, np.abs(left - right))
    scale = np.where(both_nan, 0.0, np.maximum(np.abs(left), np.abs(right)))
    relative = np.divide(absolute, scale, out=np.where(absolute == 0, 0.0, np.inf), where=scale > 0)
    absolute = np.where(np.isnan(absolute), np.inf, absolute)
    return PathResult(path, "differ", max_abs=float(absolute.max()), max_rel=float(relative.max()))


def read_manifest(directory: Path) -> dict[str, dict[str, object]]:
    return json.loads((directory / MANIFEST_NAME).read_text())["benchmarks"]


def read_side(directory: Path, record: dict[str, object] | None, label: str) -> tuple[dict[str, np.ndarray], str | None]:
    if record is None:
        return {}, f"not captured in {label}"
    if record["status"] != "ok":
        return {}, f"{label}: {record['error']}"
    with np.load(directory / str(record["file"])) as archive:
        paths: list[str] = archive["arr_0"].tolist()
        return {path: archive[f"arr_{index + 1}"] for index, path in enumerate(paths)}, None


def compare_benchmark(
    name: str,
    before_dir: Path,
    before_record: dict[str, object] | None,
    after_dir: Path,
    after_record: dict[str, object] | None,
) -> BenchmarkComparison:
    after_leaves, after_error = read_side(after_dir, after_record, "AFTER")
    if before_record is None:
        return BenchmarkComparison(name, after_error, True, (), tuple(after_leaves))
    before_leaves, before_error = read_side(before_dir, before_record, "BEFORE")
    paths = tuple(compare_leaf(path, leaf, after_leaves.get(path)) for path, leaf in before_leaves.items())
    added = tuple(path for path in after_leaves if path not in before_leaves)
    error = "; ".join(message for message in (before_error, after_error) if message) or None
    passed = before_error is None and all(result.status == "equal" for result in paths)
    return BenchmarkComparison(name, error, passed, paths, added)


def worst_path(paths: tuple[PathResult, ...]) -> PathResult | None:
    def severity(result: PathResult) -> float:
        return math.inf if result.max_rel is None else result.max_rel

    unequal = [result for result in paths if result.status != "equal"]
    return max(unequal, key=severity, default=None)


def describe(result: PathResult) -> str:
    if result.status == "differ":
        return f"max rel {result.max_rel:.3g}"
    if result.status == "changed":
        return f"changed {result.detail}"
    return result.status


def print_table(rows: list[BenchmarkComparison]) -> None:
    print(f"{'benchmark':20s} {'equal':>6s} {'differ':>7s} {'missing':>8s} {'added':>6s}  worst path")
    for row in rows:
        worst = worst_path(row.paths)
        detail = "-" if worst is None else f"{worst.path} ({describe(worst)})"
        print(
            f"{row.name:20s} {row.count('equal'):6d} {row.count('differ', 'changed'):7d} "
            f"{row.count('missing'):8d} {len(row.added):6d}  {detail}"
        )
        if row.error:
            print(f"    error: {row.error}")


def compare_captures(before_dir: Path, after_dir: Path, json_out: Path | None) -> int:
    before = read_manifest(before_dir)
    after = read_manifest(after_dir)
    names = list(dict.fromkeys([*before, *after]))
    rows = [
        compare_benchmark(name, before_dir, before.get(name), after_dir, after.get(name))
        for name in names
    ]
    print_table(rows)
    passed = all(row.passed for row in rows)
    print("PASS: every BEFORE path is present and bitwise-equal" if passed else "FAIL: drift, missing paths, or errors")
    if json_out is not None:
        report = {
            "passed": passed,
            "benchmarks": [
                {
                    "name": row.name,
                    "error": row.error,
                    "passed": row.passed,
                    "paths": [asdict(result) for result in row.paths],
                    "added": list(row.added),
                }
                for row in rows
            ],
        }
        json_out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capture_parser = commands.add_parser("capture", help="record trajectories for registry benchmarks")
    capture_parser.add_argument("--out", type=Path, required=True)
    capture_parser.add_argument("--lanes", type=int, default=8)
    capture_parser.add_argument("--steps", type=int, default=100)
    capture_parser.add_argument("--seed", type=int, default=0)
    capture_parser.add_argument("names", nargs="*", metavar="benchmark")

    compare_parser = commands.add_parser("compare", help="compare two captures path by path")
    compare_parser.add_argument("before", type=Path)
    compare_parser.add_argument("after", type=Path)
    compare_parser.add_argument("--json", type=Path)

    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare_captures(args.before, args.after, args.json)
    available = [entry.name for entry in BENCHMARK_REGISTRY]
    unknown = [name for name in args.names if name not in available]
    if unknown:
        parser.error(f"unknown benchmark(s) {unknown}; available: {available}")
    return capture(args.out, args.names or available, args.lanes, args.steps, args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
