"""Concurrent processes can populate and reuse the runner's shared JAX cache."""

from __future__ import annotations

import logging
import multiprocessing
import os
from dataclasses import dataclass
from io import StringIO
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from pathlib import Path


def _compile_cache_probe(cache_dir: str, barrier: Barrier | None, reports: Queue[tuple[int, int]]) -> None:
    os.environ["RESEARCH_JAX_CACHE_DIR"] = cache_dir

    import jax
    from experiment_definition.metric import MetricSpec, MetricType
    from research_runner.batch import _run_batch

    logs = StringIO()
    handler = logging.StreamHandler(logs)
    handler.setLevel(logging.DEBUG)
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.DEBUG)
    logging.getLogger("jax._src.compiler").setLevel(logging.DEBUG)

    jax.devices()
    if barrier is not None:
        barrier.wait(timeout=90)

    @dataclass(frozen=True)
    class Config:
        pass

    def train(config: Config, key: jax.Array):
        del config
        return None, {"score": jax.random.uniform(key)}

    _run_batch(train, [MetricSpec(name="score", type=MetricType.FLOAT)], [Config()], [0])
    output = logs.getvalue()
    reports.put(
        (
            output.count("Persistent compilation cache hit"),
            output.count("PERSISTENT COMPILATION CACHE MISS"),
        )
    )


def test_four_cold_workers_can_write_cache_then_a_warm_process_hits(tmp_path: Path) -> None:
    """Four cold processes can compile into one bounded cache without corrupting it.

    A fresh process reuses the completed entry without another cache miss.
    """
    context = multiprocessing.get_context("spawn")
    cache_dir = tmp_path / "shared-jax-cache"
    barrier = context.Barrier(4)
    reports = context.Queue()
    workers = [
        context.Process(target=_compile_cache_probe, args=(str(cache_dir), barrier, reports))
        for _ in range(4)
    ]
    warm = context.Process(target=_compile_cache_probe, args=(str(cache_dir), None, reports))

    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=120)
        assert [worker.exitcode for worker in workers] == [0, 0, 0, 0]
        cold_reports = [reports.get(timeout=10) for _ in workers]
        assert all(hits + misses > 0 for hits, misses in cold_reports)
        assert sum(misses for _, misses in cold_reports) > 0

        warm.start()
        warm.join(timeout=60)
        assert warm.exitcode == 0
        hits, misses = reports.get(timeout=10)
        assert hits > 0
        assert misses == 0
        assert list(cache_dir.glob("*-cache"))
    finally:
        for worker in [*workers, warm]:
            if worker is not None and worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)
