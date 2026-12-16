from __future__ import annotations

import json
import os
import resource
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import jax
import numpy as np
from experiment_definition.db import DatabaseManager, PlannedExecution
from experiment_definition.metric import MetricSpec
from experiment_definition.ownership import local_owner
from experiment_definition.parameter import ParameterValue
from experiment_definition.records import RunRow
from experiment_definition.status import ExecutionStatus
from research_instrument.scalar import write_execution_scalars, write_seed_batch_scalars
from research_instrument.seed_batch import write_seed_batch_curve

from .batch import BatchTiming, ChunkProgress, _run_batch
from .config import _build_config
from .git import capture_git_metadata
from .host_load import CpuTimes, mean_busy_cores, read_cpu_times
from .observations import (
    Observation,
    current_host,
    current_jax_version,
    job_key,
    record_observation,
    runtime_db_path,
)
from .types import ChunkedTrain, ExperimentSpec


@dataclass(frozen=True, slots=True)
class _RunPoint:
    """One logical run's resolved hyperparameters, including its seed."""

    run_id: int
    hyperparameters: Mapping[str, ParameterValue]


def run_experiment(
    spec: ExperimentSpec,
    *,
    max_runs_per_batch: int | None = None,
    on_batch_complete: Callable[[Path], None] | None = None,
    only: Mapping[str, str] | None = None,
):
    """Sync the spec, then plan and execute its pending batches until none remain.

    ``max_runs_per_batch`` overrides the spec's. ``only`` restricts which pending runs
    execute, per the planning service matcher.
    """
    db_path = spec.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    spec.sync(db_path)

    git_commit, git_diff = capture_git_metadata() if spec.capture_git else (None, None)

    with DatabaseManager(db_path) as database:
        database.initialize()
        experiment_row = database.get_experiment(spec.experiment.name)
        if experiment_row is None:
            raise RuntimeError(
                f"Experiment {spec.experiment.name!r} was not synced into {db_path}.",
            )
        experiment_id = experiment_row.id

    owner = local_owner()
    execution_roots: list[Path] = []
    while True:
        with DatabaseManager(db_path) as database:
            database.initialize()
            planned = database.plan_next_execution_batch(
                experiment_id,
                spec.executions_root,
                max_runs_per_batch=max_runs_per_batch if max_runs_per_batch is not None else spec.max_runs_per_batch,
                git_commit=git_commit,
                git_diff_blob=git_diff,
                only=only,
                owner=owner,
            )
        if planned is None:
            break

        root = execute_batch(
            db_path,
            planned,
            spec,
            capture_git=False,
        )
        execution_roots.append(root)
        if on_batch_complete is not None:
            on_batch_complete(root)

    return execution_roots


def execute_batch(
    db_path: Path,
    planned: PlannedExecution,
    spec: ExperimentSpec,
    *,
    capture_git: bool = True,
):
    with DatabaseManager(db_path) as database:
        database.initialize()
        runs = database.list_execution_runs(planned.execution_id)
        experiment_row = _resolve_experiment(database, runs)
    if experiment_row.name != spec.experiment.name:
        raise ValueError(
            f"Execution {planned.execution_id} belongs to experiment {experiment_row.name!r}, "
            f"not to the spec's experiment {spec.experiment.name!r}.",
        )

    try:
        with DatabaseManager(db_path) as database:
            database.initialize()
            execution_root = Path(planned.root_path)
            static_config = planned.static_config
            points = _resolve_points(database, runs, static_config)
            resolved_metrics_db = spec.metrics_db_path
            algorithm = _snapshot_hash(database, runs[0].algo_version_id)
            environment = _snapshot_hash(database, runs[0].env_version_id)
            job = job_key(algorithm, environment, runs[0].ablation, static_config)

            if capture_git:
                git_commit, git_diff = capture_git_metadata()
                database.record_execution_git_metadata(
                    planned.execution_id, git_commit, git_diff,
                )

            database.update_execution_status(
                planned.execution_id, ExecutionStatus.RUNNING, start_time=_utc_now(),
            )
    except Exception:
        with DatabaseManager(db_path) as database:
            database.initialize()
            database.fail_execution(planned.execution_id)
        raise

    try:
        execution_root.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        cpu_start = read_cpu_times()
        configs = [_build_config(spec.config, spec.choices, point.hyperparameters) for point in points]
        seeds = [run.seed for run in runs]
        metrics = _metrics_for(spec.experiment.metrics, points)
        outputs, timing = _run_batch(
            spec.train, metrics, configs, seeds, on_chunk=_progress_reporter(planned.execution_id, execution_root)
        )
        cpu_end = read_cpu_times()
        _write_metrics(
            resolved_metrics_db,
            outputs,
            metrics,
            experiment_id=experiment_row.id,
            execution_id=planned.execution_id,
            run_ids=[point.run_id for point in points],
            seeds=seeds,
        )
        runtime = _measure_runtime(time.perf_counter() - started, timing, cpu_start=cpu_start, cpu_end=cpu_end)
        metadata: dict[str, object] = {
            "runtime": _runtime_telemetry(len(points), runtime),
            "metrics": {metric.name: {"every": metric.every, "ema": metric.ema} for metric in metrics},
        }

        with DatabaseManager(db_path) as database:
            database.initialize()
            database.record_execution_artifacts(
                planned.execution_id,
                str(execution_root),
                metadata={**metadata, "metrics_db_path": str(resolved_metrics_db)},
            )
            database.update_execution_status(
                planned.execution_id, ExecutionStatus.COMPLETED, end_time=_utc_now(),
            )
    except Exception:
        with DatabaseManager(db_path) as database:
            database.initialize()
            database.fail_execution(planned.execution_id)
        raise

    runtime_db = runtime_db_path(os.environ)
    if runtime_db is not None:
        chunked = spec.train if isinstance(spec.train, ChunkedTrain) else None
        _record_observation(
            runtime_db,
            Observation(
                job=job,
                algorithm=algorithm,
                device=jax.default_backend(),
                width=len(points),
                chunk_steps=chunked.chunk if chunked else None,
                run_steps=chunked.steps(configs[0]) if chunked else None,
                nproc=runtime.nproc,
                mean_load=runtime.mean_load,
                wall_seconds=runtime.wall_seconds,
                compile_seconds=timing.compile_seconds,
                chunk_seconds=timing.chunk_seconds,
                host=current_host(),
                jax_version=current_jax_version(),
                probe=False,
                recorded_at=_utc_now(),
            ),
        )
    return execution_root


def _metrics_for(metrics: Sequence[MetricSpec], points: Sequence[_RunPoint]) -> list[MetricSpec]:
    """Keep the declarations whose ``when()`` conditions every run in the batch satisfies."""
    selected: list[MetricSpec] = []
    for metric in metrics:
        for key in metric.conditions:
            if all(key not in point.hyperparameters for point in points):
                raise ValueError(f"metric {metric.name!r} is conditioned on {key!r}, which no run in this batch declares")
        matches = [
            all(point.hyperparameters.get(key) == value for key, value in metric.conditions.items()) for point in points
        ]
        if all(matches):
            selected.append(metric)
        elif any(matches):
            raise ValueError(
                f"metric {metric.name!r} with conditions {metric.conditions} matches only some runs in this batch; "
                "conditional metrics must be conditioned on static parameters",
            )
    return selected


def _write_metrics(
    metrics_db_path: Path,
    outputs: Mapping[str, np.ndarray],
    metrics: Sequence[MetricSpec],
    *,
    experiment_id: int,
    execution_id: int,
    run_ids: Sequence[int],
    seeds: Sequence[int],
) -> None:
    """Record each output by its shape: ``[runs, T]`` is a curve, ``[runs]`` a per-run scalar, ``()`` a batch scalar."""
    every = {metric.name: metric.every for metric in metrics}
    run_scalars: dict[str, list[float]] = {}
    execution_scalars: dict[str, float] = {}
    for name, values in outputs.items():
        if values.ndim == 2:
            write_seed_batch_curve(
                metrics_db_path,
                values.tolist(),
                metric_name=name,
                experiment_id=experiment_id,
                execution_id=execution_id,
                run_ids=run_ids,
                seed_ids=seeds,
                every=every[name],
            )
        elif values.ndim == 1:
            run_scalars[name] = values.tolist()
        else:
            execution_scalars[name] = float(values)
    write_seed_batch_scalars(
        metrics_db_path,
        run_scalars,
        experiment_id=experiment_id,
        execution_id=execution_id,
        run_ids=run_ids,
        seed_ids=seeds,
    )
    write_execution_scalars(metrics_db_path, execution_scalars, experiment_id=experiment_id, execution_id=execution_id)


@dataclass(frozen=True, slots=True)
class _Runtime:
    """One batch's timing and load, shared by the execution's metadata and its runtime observation."""

    nproc: int | None
    mean_load: float | None
    wall_seconds: float
    timing: BatchTiming


def _measure_runtime(
    wall_seconds: float,
    timing: BatchTiming,
    *,
    cpu_start: CpuTimes | None,
    cpu_end: CpuTimes | None,
) -> _Runtime:
    nproc = os.environ.get("NPROC")
    cpus = os.cpu_count()
    mean_load = (
        mean_busy_cores(cpu_start, cpu_end, cpus)
        if cpu_start is not None and cpu_end is not None and cpus is not None
        else None
    )
    return _Runtime(
        nproc=int(nproc) if nproc is not None else None,
        mean_load=mean_load,
        wall_seconds=wall_seconds,
        timing=timing,
    )


def _runtime_telemetry(batch_runs: int, runtime: _Runtime) -> dict[str, int | float | str | list[float] | None]:
    return {
        "nproc": runtime.nproc,
        "batch_runs": batch_runs,
        "wall_seconds": runtime.wall_seconds,
        "compile_seconds": runtime.timing.compile_seconds,
        "chunk_seconds": list(runtime.timing.chunk_seconds),
        # ru_maxrss is in KiB on Linux
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "device": jax.default_backend(),
        "mean_load": runtime.mean_load,
    }


def _snapshot_hash(database: DatabaseManager, version_id: int | None) -> str:
    if version_id is None:
        return ""
    provenance = database.get_component_version_provenance(version_id)
    if provenance is None:
        raise RuntimeError(f"Component version id {version_id!r} is missing from the registry.")
    return provenance.code_snapshot_hash


def _record_observation(path: Path, observation: Observation) -> None:
    # Observations are advisory; a full or locked store must not fail a completed execution.
    try:
        record_observation(path, observation)
    except (sqlite3.Error, OSError) as error:
        print(f"warning: runtime observation not recorded: {error}", file=sys.stderr)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _progress_reporter(execution_id: int, execution_root: Path) -> Callable[[ChunkProgress], None]:
    progress_path = execution_root / "progress.jsonl"
    chunk_seconds: list[float] = []

    def report(progress: ChunkProgress) -> None:
        chunk_seconds.append(progress.seconds)
        record = {
            "chunk": progress.chunk,
            "chunks": progress.chunks,
            "done_steps": progress.done_steps,
            "total_steps": progress.total_steps,
            "seconds": progress.seconds,
            "time": _utc_now(),
        }
        with progress_path.open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(format_progress(execution_id, progress, sum(chunk_seconds) / len(chunk_seconds)), file=sys.stderr)

    return report


def format_progress(execution_id: int, progress: ChunkProgress, mean_seconds: float) -> str:
    line = (
        f"execution {execution_id}: chunk {progress.chunk}/{progress.chunks} "
        f"({progress.done_steps}/{progress.total_steps} steps), {progress.seconds:.1f} s/chunk"
    )
    remaining = progress.chunks - progress.chunk
    if remaining:
        line += f", ~{_format_duration(mean_seconds * remaining)} left"
    return line


def _format_duration(seconds: float) -> str:
    hours, rest = divmod(round(seconds), 3600)
    minutes, whole_seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{whole_seconds:02d}s"
    return f"{whole_seconds}s"


def _resolve_experiment(database: DatabaseManager, runs: list[RunRow]):
    if not runs:
        raise ValueError("Execution has no linked logical runs.")
    experiment_row = database.get_experiment_by_id(runs[0].experiment_id)
    if experiment_row is None:
        raise RuntimeError(
            f"Experiment id {runs[0].experiment_id!r} is missing from the registry.",
        )
    return experiment_row


def _resolve_points(
    database: DatabaseManager,
    runs: list[RunRow],
    static_config: Mapping[str, ParameterValue],
) -> tuple[_RunPoint, ...]:
    config_cache: dict[int, dict[str, ParameterValue]] = {}
    points: list[_RunPoint] = []
    for run in runs:
        if run.hyper_id not in config_cache:
            hyper_config = database.get_hyperparam_config(run.hyper_id)
            if hyper_config is None:
                raise ValueError(f"Missing hyperparameter config for run {run.id}.")
            config_cache[run.hyper_id] = dict(hyper_config.hyperparameters)
        hyperparameters = {**config_cache[run.hyper_id], "seed": run.seed}
        for key, value in static_config.items():
            if hyperparameters.get(key) != value:
                raise ValueError(
                    f"Run {run.id} static parameter {key!r} ({hyperparameters.get(key)!r}) "
                    f"does not match the batch's static config value {value!r}.",
                )
        points.append(_RunPoint(run_id=run.id, hyperparameters=hyperparameters))
    return tuple(points)
