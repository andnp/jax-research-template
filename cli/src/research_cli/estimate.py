"""Project a spec's pending sweep under each candidate strategy, from recorded runtimes, without running it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from experiment_definition.db import DatabaseManager, RunBatch
from research_runner.config import _build_config
from research_runner.observations import (
    Observation,
    current_host,
    current_jax_version,
    job_identity,
    read_observations,
    runtime_db_path,
)
from research_runner.runner import format_duration
from research_runner.runtime_model import RuntimeModel
from research_runner.simulate import Objective, PendingJob, Projection, Strategy, best_projection
from research_runner.types import ChunkedTrain, ExperimentSpec


def read_host_observations(environment: Mapping[str, str]) -> list[Observation]:
    """Return this host's observations under this JAX version, or none when recording is disabled."""
    path = runtime_db_path(environment)
    if path is None:
        return []
    return read_observations(path, host=current_host(), jax_version=current_jax_version())


def pending_jobs(
    database: DatabaseManager,
    experiment_spec: ExperimentSpec,
    train: ChunkedTrain,
    batches: Sequence[RunBatch],
) -> dict[str, PendingJob]:
    """Sum each group's pending runs into one job, keyed by group, sized by the run length its first batch's config implies."""
    groups: dict[str, list[RunBatch]] = {}
    for batch in batches:
        groups.setdefault(batch.group_key, []).append(batch)
    jobs = {}
    for key, group in groups.items():
        first = group[0]
        job, algorithm = job_identity(
            database, first.algo_version_id, first.env_version_id, first.ablation, first.static_config,
        )
        config = _build_config(experiment_spec.config, experiment_spec.choices, first.static_config)
        runs = sum(len(batch.run_ids) for batch in group)
        jobs[key] = PendingJob(job, algorithm, runs=runs, steps=train.steps(config))
    return jobs


def format_header(name: str, batches: Sequence[RunBatch]) -> str:
    groups = len({batch.group_key for batch in batches})
    runs = sum(len(batch.run_ids) for batch in batches)
    return f"Spec '{name}': {groups} group(s), {runs} pending run(s)"


def format_table(
    candidates: Sequence[Strategy],
    projections: Sequence[Projection | None],
    objective: Objective,
) -> list[str]:
    """One row per candidate, then the best one by the objective; unprojectable candidates say so."""
    best = best_projection([projection for projection in projections if projection is not None], objective)
    width = max(len(strategy.label) for strategy in candidates)
    lines = [f"  {'strategy':<{width}}  {'finish':>8}  {'cpu core-h':>10}  note"]
    for strategy, projection in zip(candidates, projections, strict=True):
        if projection is None:
            cells = ("-", "-", "unmeasured")
        else:
            note = "borrowed" if projection.borrowed else ""
            cells = (
                format_duration(projection.finish_seconds),
                f"{projection.cpu_core_seconds / 3600:.1f}",
                note,
            )
        marker = "*" if projection is not None and projection is best else " "
        lines.append(f"{marker} {strategy.label:<{width}}  {cells[0]:>8}  {cells[1]:>10}  {cells[2]}".rstrip())
    if best is not None:
        lines.append(f"* best ({objective}): {best.strategy.label}")
    return lines


def format_model(model: RuntimeModel, observation_count: int) -> list[str]:
    """The fitted devices' typical prediction error, or the hint to run batches when nothing is recorded."""
    if observation_count == 0:
        return ["  hint: no runtime observations yet; run some batches first"]
    errors = [
        f"{device} ×{error:.2f} typical error"
        for device in sorted(model.devices)
        if (error := model.typical_error(device)) is not None
    ]
    if not errors:
        return ["  model: no observation has usable chunk timings"]
    return [f"  model: {', '.join(errors)} (from {observation_count} observations)"]


def format_coverage(model: RuntimeModel, jobs: Sequence[PendingJob], devices: Sequence[str]) -> list[str]:
    """Per device, how many groups the model predicts only by borrowing and how many it cannot predict."""
    lines = []
    for device in devices:
        borrowed = 0
        unmeasured = 0
        for job in jobs:
            prediction = model.per_step(job.job, job.algorithm, device, width=1, load=1.0)
            if prediction is None:
                unmeasured += 1
            elif prediction.borrowed:
                borrowed += 1
        lines.append(f"  {device}: {borrowed} borrowed, {unmeasured} unmeasured group(s)")
    return lines
