"""Measure a pending group's cost by running the first chunks of one batch, without producing results."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path

import jax
from experiment_definition.db import DatabaseManager

from .batch import _run_batch
from .config import _build_config
from .host_load import read_cpu_times
from .observations import Observation, current_host, current_jax_version, job_identity, runtime_db_path
from .runner import _measure_runtime, _metrics_for, _record_observation, _resolve_points, _utc_now
from .types import ChunkedTrain, ExperimentSpec


def probe_group(
    spec: ExperimentSpec,
    db_path: Path,
    group_key: str,
    *,
    width: int,
    chunks: int,
    only: Mapping[str, str] | None = None,
) -> Observation:
    """Time the first ``chunks`` chunks of ``width`` runs from a pending group, and record the observation.

    The group's runs stay pending: nothing is planned, executed or written beyond the observation.
    """
    train = spec.train
    if not isinstance(train, ChunkedTrain):
        raise ValueError("only a chunked train can be probed, since a probe times the first chunks of a run")
    with DatabaseManager(db_path) as database:
        database.initialize()
        experiment_row = database.get_experiment(spec.experiment.name)
        if experiment_row is None:
            raise RuntimeError(f"Experiment {spec.experiment.name!r} was not synced into {db_path}.")
        batches = database.list_unsatisfied_run_batches(experiment_row.id, max_runs_per_batch=None, only=only)
        matching = [batch for batch in batches if batch.group_key == group_key]
        if not matching:
            raise ValueError(f"no pending batch in group {group_key!r}")
        batch = matching[0]
        runs_by_id = {run.id: run for run in database.list_runs(experiment_row.id)}
        runs = [runs_by_id[run_id] for run_id in batch.run_ids[:width]]
        points = _resolve_points(database, runs, batch.static_config)
        job, algorithm = job_identity(
            database, batch.algo_version_id, batch.env_version_id, batch.ablation, batch.static_config,
        )

    configs = [_build_config(spec.config, spec.choices, point.hyperparameters) for point in points]
    seeds = [run.seed for run in runs]
    metrics = _metrics_for(spec.experiment.metrics, points)
    cpu_start = read_cpu_times()
    started = time.perf_counter()
    _, timing = _run_batch(train, metrics, configs, seeds, max_chunks=chunks)
    wall_seconds = time.perf_counter() - started
    cpu_end = read_cpu_times()
    runtime = _measure_runtime(wall_seconds, timing, cpu_start=cpu_start, cpu_end=cpu_end)

    observation = Observation(
        job=job,
        algorithm=algorithm,
        device=jax.default_backend(),
        width=len(points),
        chunk_steps=train.chunk,
        run_steps=train.steps(configs[0]),
        nproc=runtime.nproc,
        mean_load=runtime.mean_load,
        wall_seconds=runtime.wall_seconds,
        compile_seconds=timing.compile_seconds,
        chunk_seconds=timing.chunk_seconds,
        host=current_host(),
        jax_version=current_jax_version(),
        probe=True,
        recorded_at=_utc_now(),
    )
    runtime_db = runtime_db_path(os.environ)
    if runtime_db is not None:
        _record_observation(runtime_db, observation)
    return observation
