"""Tests for the queue simulator that projects a sweep's finish under a strategy."""

import math

import pytest
from research_runner.runtime_model import DeviceFit, RuntimeModel
from research_runner.simulate import (
    Objective,
    PendingJob,
    Projection,
    Strategy,
    best_projection,
    candidate_strategies,
    simulate,
)

_ALGORITHM = "algo"


def _fit(alpha: float, beta: float) -> DeviceFit:
    return DeviceFit(
        alpha=alpha,
        beta=beta,
        log_costs={"job-a": math.log(1.0), "job-b": math.log(1.0)},
        compile_seconds={"job-a": 0.0, "job-b": 0.0},
        algorithms={"job-a": _ALGORITHM, "job-b": _ALGORITHM},
        log_residuals=(),
    )


def _model(cpu_beta: float = 0.0, gpu_alpha: float = 0.0) -> RuntimeModel:
    return RuntimeModel(devices={"cpu": _fit(alpha=1.0, beta=cpu_beta), "gpu": _fit(alpha=gpu_alpha, beta=0.0)})


def test_one_cpu_worker_runs_batches_back_to_back_and_finishes_at_their_sum() -> None:
    """Batches run one after another on the single CPU slot, and the finish is their total."""
    jobs = (PendingJob("job-a", _ALGORITHM, runs=2, steps=1), PendingJob("job-b", _ALGORITHM, runs=2, steps=1))

    projection = simulate(_model(), jobs, Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is not None
    assert [batch.job for batch in projection.batches] == ["job-a", "job-b", "job-a", "job-b"]
    assert [batch.start for batch in projection.batches] == [0.0, 1.0, 2.0, 3.0]
    assert projection.finish_seconds == 4.0


def test_each_batch_comes_from_the_job_with_the_most_remaining_runs() -> None:
    """The supervisor's rule, applied per batch: the job with the most pending runs is served next."""
    jobs = (PendingJob("job-a", _ALGORITHM, runs=1, steps=1), PendingJob("job-b", _ALGORITHM, runs=3, steps=1))

    projection = simulate(_model(), jobs, Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is not None
    assert [batch.job for batch in projection.batches] == ["job-b", "job-b", "job-a", "job-b"]


def test_whole_group_gpu_batch_costs_the_same_at_any_width() -> None:
    """With no width scaling on the GPU, a batch of all 10 runs takes as long as a single run."""
    strategy = Strategy(cpu_workers=0, cpu_width=None, gpu=True, gpu_width=None)

    ten_runs = simulate(_model(), (PendingJob("job-a", _ALGORITHM, runs=10, steps=1),), strategy)
    one_run = simulate(_model(), (PendingJob("job-a", _ALGORITHM, runs=1, steps=1),), strategy)

    assert ten_runs is not None
    assert one_run is not None
    assert [(batch.width, batch.end) for batch in ten_runs.batches] == [(10, 1.0)]
    assert ten_runs.finish_seconds == one_run.finish_seconds == 1.0


def test_gpu_takes_the_first_batch_and_all_batches_at_one_instant_share_a_load() -> None:
    """The GPU slot is filled first, and it holds a host thread that slows the CPU batches beside it."""
    jobs = (PendingJob("job-a", _ALGORITHM, runs=3, steps=1),)
    strategy = Strategy(cpu_workers=2, cpu_width=1, gpu=True, gpu_width=1)

    projection = simulate(_model(cpu_beta=0.5), jobs, strategy)

    assert projection is not None
    assert [batch.device for batch in projection.batches] == ["gpu", "cpu", "cpu"]
    assert [batch.start for batch in projection.batches] == [0.0, 0.0, 0.0]
    assert [batch.end for batch in projection.batches] == [1.0, 2.0, 2.0]


def test_a_batch_started_alone_is_cheaper_than_one_started_beside_two_others() -> None:
    """Contention counts the busy slots at the moment a batch starts."""
    alone = simulate(
        _model(cpu_beta=0.5),
        (PendingJob("job-a", _ALGORITHM, runs=1, steps=1),),
        Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None),
    )
    beside_two = simulate(
        _model(cpu_beta=0.5),
        (PendingJob("job-a", _ALGORITHM, runs=3, steps=1),),
        Strategy(cpu_workers=3, cpu_width=1, gpu=False, gpu_width=None),
    )

    assert alone is not None
    assert beside_two is not None
    assert alone.finish_seconds == 1.0
    assert beside_two.finish_seconds == 2.0


def test_cpu_core_seconds_counts_only_cpu_batches() -> None:
    """The GPU batch runs beside the CPU batch, but only the CPU batch uses a core."""
    jobs = (PendingJob("job-a", _ALGORITHM, runs=2, steps=1),)
    strategy = Strategy(cpu_workers=1, cpu_width=1, gpu=True, gpu_width=1)

    projection = simulate(_model(), jobs, strategy)

    assert projection is not None
    assert projection.finish_seconds == 1.0
    assert projection.cpu_core_seconds == 1.0


def test_a_job_the_model_does_not_measure_borrows_its_algorithms_cost() -> None:
    """An unmeasured job with a known algorithm is predicted and marked as borrowed."""
    jobs = (PendingJob("job-c", _ALGORITHM, runs=1, steps=1),)

    projection = simulate(_model(), jobs, Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is not None
    assert projection.borrowed is True
    assert [batch.borrowed for batch in projection.batches] == [True]


def test_a_measured_job_is_not_borrowed() -> None:
    """Predictions from the job's own measurements are not marked as borrowed."""
    jobs = (PendingJob("job-a", _ALGORITHM, runs=1, steps=1),)

    projection = simulate(_model(), jobs, Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is not None
    assert projection.borrowed is False


def test_a_job_unknown_to_the_model_and_its_algorithm_has_no_projection() -> None:
    """Without any measured cost for the job or its algorithm, the simulation cannot predict a batch."""
    jobs = (PendingJob("job-x", "unknown-algorithm", runs=1, steps=1),)

    projection = simulate(_model(), jobs, Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is None


def test_no_jobs_finish_at_zero_with_no_batches() -> None:
    """An empty queue finishes immediately."""
    projection = simulate(_model(), (), Strategy(cpu_workers=1, cpu_width=1, gpu=False, gpu_width=None))

    assert projection is not None
    assert projection.finish_seconds == 0.0
    assert projection.batches == ()


@pytest.mark.parametrize(
    ("cpu_workers", "cpu_width", "gpu", "gpu_width"),
    [(-1, 1, False, None), (1, 0, False, None), (0, None, True, 0), (0, None, False, None)],
)
def test_invalid_strategies_are_rejected(cpu_workers: int, cpu_width: int | None, gpu: bool, gpu_width: int | None) -> None:
    """A strategy needs non-negative CPU workers, positive widths, and at least one slot."""
    with pytest.raises(ValueError):
        Strategy(cpu_workers, cpu_width, gpu, gpu_width)


def test_strategy_labels_name_each_device_and_width() -> None:
    """Labels show CPU workers and width, and GPU width, with ∞ for the whole group."""
    assert Strategy(12, 5, True, None).label == "cpu 12×w5 + gpu w∞"
    assert Strategy(12, None, False, None).label == "cpu 12×w∞"
    assert Strategy(0, None, True, 10).label == "gpu w10"


def test_cpu_candidates_without_a_gpu_vary_only_the_cpu_width() -> None:
    """Without a GPU, the candidates are CPU-only strategies at widths 1, 2, 5 and the whole group."""
    assert candidate_strategies(12, gpu=False) == [
        Strategy(12, 1, False, None),
        Strategy(12, 2, False, None),
        Strategy(12, 5, False, None),
        Strategy(12, None, False, None),
    ]


def test_gpu_candidates_add_gpu_only_and_gpu_with_cpu_at_each_width() -> None:
    """With a GPU, the GPU-only strategy comes first, then CPU+GPU at each CPU width, all on the whole GPU group."""
    assert candidate_strategies(12, gpu=True) == [
        Strategy(12, 1, False, None),
        Strategy(12, 2, False, None),
        Strategy(12, 5, False, None),
        Strategy(12, None, False, None),
        Strategy(0, None, True, None),
        Strategy(11, 1, True, None),
        Strategy(11, 2, True, None),
        Strategy(11, 5, True, None),
        Strategy(11, None, True, None),
    ]


def test_the_gpu_slot_takes_a_thread_from_the_budget_of_cpu_plus_gpu_candidates() -> None:
    """CPU+GPU candidates never exceed the budget: the GPU worker holds one thread, so they have budget - 1 CPU workers."""
    gpu_candidates = [strategy for strategy in candidate_strategies(4, gpu=True) if strategy.gpu and strategy.cpu_workers]

    assert {strategy.cpu_workers + 1 for strategy in gpu_candidates} == {4}


def test_a_budget_of_one_leaves_no_room_for_cpu_plus_gpu_candidates() -> None:
    """With one thread the GPU slot takes it all, so only the CPU-only and GPU-only strategies remain."""
    assert candidate_strategies(1, gpu=True) == [
        Strategy(1, 1, False, None),
        Strategy(1, 2, False, None),
        Strategy(1, 5, False, None),
        Strategy(1, None, False, None),
        Strategy(0, None, True, None),
    ]


def _projection(finish_seconds: float, cpu_core_seconds: float) -> Projection:
    return Projection(
        strategy=Strategy(1, None, False, None),
        finish_seconds=finish_seconds,
        cpu_core_seconds=cpu_core_seconds,
        batches=(),
        borrowed=False,
    )


def test_time_objective_picks_the_fastest_finish() -> None:
    """The time objective ignores CPU work and takes the smallest finish."""
    fastest = _projection(100.0, cpu_core_seconds=50.0)
    cheap = _projection(120.0, cpu_core_seconds=5.0)

    assert best_projection([cheap, fastest], "time") is fastest


def test_cores_objective_accepts_a_slower_projection_within_ten_percent() -> None:
    """Among projections within 10 % of the fastest finish, the cores objective takes the least CPU work."""
    fastest = _projection(100.0, cpu_core_seconds=50.0)
    frugal = _projection(105.0, cpu_core_seconds=20.0)

    assert best_projection([fastest, frugal], "cores") is frugal


def test_cores_objective_ignores_a_cheaper_projection_beyond_ten_percent() -> None:
    """A projection more than 10 % slower than the fastest is never picked, however little CPU work it needs."""
    fastest = _projection(100.0, cpu_core_seconds=50.0)
    frugal = _projection(105.0, cpu_core_seconds=20.0)
    too_slow = _projection(120.0, cpu_core_seconds=5.0)

    assert best_projection([fastest, frugal, too_slow], "cores") is frugal


@pytest.mark.parametrize("objective", ["time", "cores"])
def test_no_projections_have_no_best(objective: Objective) -> None:
    """With nothing to choose from, there is no best projection."""
    assert best_projection([], objective) is None
