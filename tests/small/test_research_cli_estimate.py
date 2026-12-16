"""The estimate report's lines: the strategy table, the model summary, and the coverage of each device."""

import math

from experiment_definition._types import RunBatch
from research_cli.estimate import format_coverage, format_header, format_model, format_table
from research_runner.runtime_model import DeviceFit, RuntimeModel
from research_runner.simulate import PendingJob, Projection, Strategy


def _batch(group_key: str, run_ids: list[int]) -> RunBatch:
    return RunBatch(None, None, None, {}, None, run_ids, group_key)


def _projection(strategy: Strategy, finish_seconds: float, cpu_core_seconds: float, borrowed: bool = False) -> Projection:
    return Projection(
        strategy=strategy,
        finish_seconds=finish_seconds,
        cpu_core_seconds=cpu_core_seconds,
        batches=(),
        borrowed=borrowed,
    )


def _model(devices: dict[str, dict[str, float]]) -> RuntimeModel:
    """A model whose devices measured the given jobs, each with its own cost."""
    fits = {
        device: DeviceFit(
            alpha=1.0,
            beta=0.0,
            log_costs={job: math.log(cost) for job, cost in costs.items()},
            compile_seconds={job: 0.0 for job in costs},
            algorithms={job: "algo" for job in costs},
            log_residuals=(0.0,),
        )
        for device, costs in devices.items()
    }
    return RuntimeModel(devices=fits)


def test_header_counts_groups_once_and_sums_their_pending_runs() -> None:
    """Batches split from one group count as one group, while every batch's runs count."""
    batches = [_batch("g1", [1, 2]), _batch("g1", [3]), _batch("g2", [4, 5])]

    assert format_header("suite", batches) == "Spec 'suite': 2 group(s), 5 pending run(s)"


def test_table_marks_the_best_row_and_names_unprojectable_and_borrowed_rows() -> None:
    """Each candidate gets a row; the best one is starred, and unmeasured or borrowed rows say so."""
    cpu = Strategy(12, None, False, None)
    gpu = Strategy(0, None, True, None)
    borrowed_gpu = Strategy(12, 1, True, None)
    candidates = [cpu, gpu, borrowed_gpu, Strategy(12, 2, False, None)]
    projections = [
        _projection(cpu, 18720.0, 3600.0 * 61.3),
        _projection(gpu, 11400.0, 0.0),
        _projection(borrowed_gpu, 12000.0, 1.0, borrowed=True),
        None,
    ]

    lines = format_table(candidates, projections, "time")

    header, *rows, best = lines
    assert header.startswith("  strategy")
    assert rows[0].startswith("  cpu 12×w∞") and "5h12m" in rows[0] and "61.3" in rows[0]
    assert rows[1].startswith("* gpu w∞") and "3h10m" in rows[1]
    assert rows[2].endswith("borrowed") and not rows[2].startswith("*")
    assert rows[3].startswith("  cpu 12×w2") and rows[3].endswith("unmeasured")
    assert best == "* best (time): gpu w∞"


def test_table_with_no_projection_has_no_best_line() -> None:
    """When nothing can be projected, every row is unmeasured and no best strategy is named."""
    candidates = [Strategy(4, 1, False, None)]

    lines = format_table(candidates, [None], "cores")

    assert lines[-1].endswith("unmeasured")
    assert not any(line.startswith("* best") for line in lines)


def test_model_line_reports_each_fitted_devices_typical_error_and_observation_count() -> None:
    """The fitted devices appear in name order, with the observations they were fitted from."""
    model = _model({"gpu": {"job-a": 2.0}, "cpu": {"job-a": 1.0}})

    assert format_model(model, observation_count=46) == [
        "  model: cpu ×1.00 typical error, gpu ×1.00 typical error (from 46 observations)",
    ]


def test_no_observations_point_to_running_batches() -> None:
    """Without observations there is no model to describe, only the hint to record some."""
    assert format_model(_model({}), observation_count=0) == [
        "  hint: no runtime observations yet; run some batches first",
    ]


def test_observations_without_chunk_timings_leave_no_usable_model() -> None:
    """Observations of plain trains carry no chunk timings, so no device is fitted from them."""
    assert format_model(_model({}), observation_count=3) == ["  model: no observation has usable chunk timings"]


def test_coverage_counts_groups_borrowed_from_their_algorithm_and_unmeasured_ones() -> None:
    """A group whose own job is measured is neither; one sharing a measured job's algorithm is borrowed; the rest are unmeasured."""
    model = _model({"cpu": {"measured": 1.0}})
    jobs = [
        PendingJob("measured", "algo", runs=2, steps=10),
        PendingJob("unseen", "algo", runs=2, steps=10),
        PendingJob("other", "other-algo", runs=2, steps=10),
    ]

    assert format_coverage(model, jobs, ["cpu", "gpu"]) == [
        "  cpu: 1 borrowed, 1 unmeasured group(s)",
        "  gpu: 0 borrowed, 3 unmeasured group(s)",
    ]
