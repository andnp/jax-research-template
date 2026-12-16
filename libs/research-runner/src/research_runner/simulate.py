"""Simulate the supervisor's queue to project a sweep's finish time under one strategy."""

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter
from typing import Literal

from research_runner.runtime_model import RuntimeModel

Objective = Literal["time", "cores"]
_CPU_WIDTHS: tuple[int | None, ...] = (1, 2, 5, None)
_CORE_SECONDS_TOLERANCE = 1.1


@dataclass(frozen=True)
class PendingJob:
    """One group: `runs` pending runs of `steps` steps each."""

    job: str
    algorithm: str
    runs: int
    steps: int


@dataclass(frozen=True)
class Strategy:
    """CPU slots of one thread each, plus an optional GPU slot; a None width takes the whole remaining group."""

    cpu_workers: int
    cpu_width: int | None
    gpu: bool
    gpu_width: int | None

    def __post_init__(self) -> None:
        if self.cpu_workers < 0:
            raise ValueError("cpu_workers must be >= 0")
        for width in (self.cpu_width, self.gpu_width):
            if width is not None and width < 1:
                raise ValueError("widths must be >= 1")
        if self.cpu_workers == 0 and not self.gpu:
            raise ValueError("a strategy needs at least one slot")

    @property
    def label(self) -> str:
        parts = []
        if self.cpu_workers:
            parts.append(f"cpu {self.cpu_workers}×w{_width_label(self.cpu_width)}")
        if self.gpu:
            parts.append(f"gpu w{_width_label(self.gpu_width)}")
        return " + ".join(parts)


@dataclass(frozen=True)
class SimulatedBatch:
    device: str
    job: str
    width: int
    start: float
    end: float
    borrowed: bool


@dataclass(frozen=True)
class Projection:
    strategy: Strategy
    finish_seconds: float
    cpu_core_seconds: float
    batches: tuple[SimulatedBatch, ...]
    borrowed: bool


def simulate(
    model: RuntimeModel,
    jobs: Sequence[PendingJob],
    strategy: Strategy,
    *,
    external_load: float = 0.0,
) -> Projection | None:
    """Project the finish of `jobs` under `strategy`, or None if the model cannot predict a batch."""
    remaining = [job.runs for job in jobs]
    slot_devices = (["gpu"] if strategy.gpu else []) + ["cpu"] * strategy.cpu_workers
    free = list(range(len(slot_devices)))
    running: list[tuple[float, int, int]] = []
    batches: list[SimulatedBatch] = []
    now = 0.0
    sequence = 0
    while True:
        while running and running[0][0] <= now:
            free.append(heapq.heappop(running)[2])
        free.sort()
        started: list[tuple[int, str, PendingJob, int]] = []
        while free:
            job_index = _next_job(remaining)
            if job_index is None:
                break
            slot = free.pop(0)
            device = slot_devices[slot]
            width = strategy.gpu_width if device == "gpu" else strategy.cpu_width
            pending = remaining[job_index]
            runs = pending if width is None else min(width, pending)
            remaining[job_index] = pending - runs
            started.append((slot, device, jobs[job_index], runs))

        # Every busy slot holds a host thread, so all batches started at this instant share one load.
        load = len(slot_devices) - len(free) + external_load
        predictions = []
        for _, device, job, runs in started:
            prediction = model.batch(job.job, job.algorithm, device, runs, load, job.steps)
            if prediction is None:
                return None
            predictions.append(prediction)
        for (slot, device, job, runs), prediction in zip(started, predictions, strict=True):
            end = now + prediction.seconds
            heapq.heappush(running, (end, sequence, slot))
            sequence += 1
            batches.append(
                SimulatedBatch(
                    device=device,
                    job=job.job,
                    width=runs,
                    start=now,
                    end=end,
                    borrowed=prediction.borrowed,
                )
            )
        if not running:
            break
        now = running[0][0]

    return Projection(
        strategy=strategy,
        finish_seconds=max((batch.end for batch in batches), default=0.0),
        cpu_core_seconds=sum(batch.end - batch.start for batch in batches if batch.device == "cpu"),
        batches=tuple(batches),
        borrowed=any(batch.borrowed for batch in batches),
    )


def candidate_strategies(budget: int, *, gpu: bool) -> list[Strategy]:
    """The CPU-only strategies at each width, then the GPU-only and CPU+GPU ones when a GPU is available.

    The budget counts threads, and the GPU slot holds one of them, so CPU+GPU candidates have one CPU worker fewer.
    """
    candidates = [Strategy(budget, width, False, None) for width in _CPU_WIDTHS]
    if gpu:
        candidates.append(Strategy(0, None, True, None))
        if budget > 1:
            candidates.extend(Strategy(budget - 1, width, True, None) for width in _CPU_WIDTHS)
    return candidates


def best_projection(projections: Sequence[Projection], objective: Objective) -> Projection | None:
    """The fastest projection, or for `cores` the least CPU work among those near the fastest finish."""
    if not projections:
        return None
    if objective == "time":
        return min(projections, key=attrgetter("finish_seconds"))
    fastest = min(projection.finish_seconds for projection in projections)
    near_fastest = [
        projection for projection in projections if projection.finish_seconds <= fastest * _CORE_SECONDS_TOLERANCE
    ]
    return min(near_fastest, key=attrgetter("cpu_core_seconds"))


def _next_job(remaining: Sequence[int]) -> int | None:
    """The job with the most remaining runs, the first given on ties, as the supervisor picks groups."""
    pending = [index for index, runs in enumerate(remaining) if runs > 0]
    if not pending:
        return None
    return max(pending, key=remaining.__getitem__)


def _width_label(width: int | None) -> str:
    return "∞" if width is None else str(width)
