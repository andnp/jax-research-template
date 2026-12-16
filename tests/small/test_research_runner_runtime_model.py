"""Tests for the runtime model fitted from observed chunk timings."""

import math
import statistics
from dataclasses import replace

import pytest
from research_runner.observations import Observation
from research_runner.runtime_model import fit_runtime_model, steady_seconds_per_step

_CHUNK_STEPS = 100
_ALPHA = 0.9
_BETA = 0.12
_JOB_COSTS = {"job-a": 0.01, "job-b": 0.05, "job-c": 0.002}
_WIDTHS = (1, 2, 5, 10)
_LOADS = (1.0, 4.0, 12.0)


def _observation(
    job: str,
    device: str,
    width: int,
    load: float | None,
    per_step: float,
    *,
    compile_seconds: float = 0.5,
    algorithm: str | None = None,
) -> Observation:
    chunk = per_step * _CHUNK_STEPS
    return Observation(
        job=job,
        algorithm=algorithm or f"{job}-algorithm",
        device=device,
        width=width,
        chunk_steps=_CHUNK_STEPS,
        run_steps=1000,
        nproc=None,
        mean_load=load,
        wall_seconds=chunk * 13,
        compile_seconds=compile_seconds,
        chunk_seconds=(chunk * 10, chunk, chunk, chunk),
        host="host-a",
        jax_version="0.11.1",
        probe=False,
        recorded_at="2026-12-15T00:00:00+00:00",
    )


def _plain_train(job: str, device: str) -> Observation:
    return replace(_observation(job, device, 1, 1.0, 0.1), chunk_steps=None, chunk_seconds=())


def _cpu_observations(
    widths: tuple[int, ...] = _WIDTHS, loads: tuple[float, ...] = _LOADS
) -> list[Observation]:
    return [
        _observation(job, "cpu", width, load, cost * width**_ALPHA * (1 + _BETA * (load - 1)))
        for job, cost in _JOB_COSTS.items()
        for width in widths
        for load in loads
    ]


def test_steady_time_excludes_warm_up_chunk() -> None:
    """The slow first chunk is dropped before the per-step median is taken."""
    observation = _observation("job-a", "cpu", 2, 1.0, 0.02)

    assert steady_seconds_per_step(observation) == pytest.approx(0.02)


def test_single_chunk_is_used_as_is() -> None:
    """With one chunk there is no warm-up to exclude."""
    observation = replace(_observation("job-a", "cpu", 2, 1.0, 0.02), chunk_seconds=(2.0,))

    assert steady_seconds_per_step(observation) == pytest.approx(0.02)


def test_plain_train_has_no_steady_time() -> None:
    """A plain train without chunk steps yields no per-step time."""
    assert steady_seconds_per_step(_plain_train("job-a", "cpu")) is None


def test_fit_recovers_known_width_and_contention_curves() -> None:
    """Exact synthetic CPU data gives back the generating alpha, beta and job costs."""
    cpu = fit_runtime_model(_cpu_observations()).devices["cpu"]

    assert cpu.alpha == pytest.approx(_ALPHA, abs=0.02)
    assert cpu.beta == pytest.approx(_BETA, abs=0.01)
    for job, cost in _JOB_COSTS.items():
        assert math.exp(cpu.log_costs[job]) == pytest.approx(cost, rel=0.02)
    assert math.exp(statistics.median(abs(residual) for residual in cpu.log_residuals)) == pytest.approx(1.0, abs=0.05)


def test_gpu_observations_do_not_change_cpu_fit() -> None:
    """Each device is fitted alone, so a GPU's measurements leave the CPU curves untouched."""
    cpu_only = fit_runtime_model(_cpu_observations()).devices["cpu"]
    gpu = [_observation("job-a", "gpu", width, 1.0, 0.001 * width**0.2) for width in _WIDTHS]

    with_gpu = fit_runtime_model([*_cpu_observations(), *gpu]).devices["cpu"]

    assert with_gpu.alpha == pytest.approx(cpu_only.alpha)
    assert with_gpu.beta == pytest.approx(cpu_only.beta)
    assert dict(with_gpu.log_costs) == pytest.approx(dict(cpu_only.log_costs))


def test_priors_decide_when_width_and_load_do_not_vary() -> None:
    """With one width and load the data cannot separate the terms, so the priors set alpha and beta."""
    observations = [_observation(job, "cpu", 4, 2.0, cost * 4) for job, cost in _JOB_COSTS.items()]
    model = fit_runtime_model(observations)
    cpu = model.devices["cpu"]

    assert cpu.alpha == pytest.approx(1.0, abs=1e-6)
    assert cpu.beta == pytest.approx(0.1, abs=0.005)
    for job, cost in _JOB_COSTS.items():
        prediction = model.per_step(job, f"{job}-algorithm", "cpu", 4, 2.0)
        assert prediction is not None
        assert prediction.seconds == pytest.approx(cost * 4)


def test_measured_job_is_predicted_from_its_own_cost() -> None:
    """A job the device has run is predicted from its own measured cost and is not borrowed."""
    model = fit_runtime_model(_cpu_observations())

    prediction = model.per_step("job-b", "job-b-algorithm", "cpu", 1, 1.0)

    assert prediction is not None
    assert prediction.seconds == pytest.approx(_JOB_COSTS["job-b"], rel=0.02)
    assert prediction.borrowed is False


def test_unseen_job_borrows_geometric_mean_cost_of_its_algorithm() -> None:
    """An unseen job with a known algorithm takes the geometric mean of that algorithm's measured costs."""
    model = fit_runtime_model(
        [
            _observation("job-a", "cpu", 1, 1.0, 0.01, algorithm="shared"),
            _observation("job-b", "cpu", 1, 1.0, 0.04, algorithm="shared"),
        ]
    )

    prediction = model.per_step("job-new", "shared", "cpu", 1, 1.0)

    assert prediction is not None
    assert prediction.seconds == pytest.approx(0.02)
    assert prediction.borrowed is True


def test_borrowed_batch_uses_median_compile_seconds_of_its_algorithm() -> None:
    """A borrowed batch adds the median compile time of the algorithm's jobs, not their mean."""
    model = fit_runtime_model(
        [
            _observation("job-a", "cpu", 1, 1.0, 0.01, algorithm="shared", compile_seconds=1.0),
            _observation("job-b", "cpu", 1, 1.0, 0.04, algorithm="shared", compile_seconds=3.0),
            _observation("job-c", "cpu", 1, 1.0, 0.04, algorithm="shared", compile_seconds=8.0),
        ]
    )
    per_step = model.per_step("job-new", "shared", "cpu", 1, 1.0)

    prediction = model.batch("job-new", "shared", "cpu", 1, 1.0, steps=100)

    assert per_step is not None
    assert prediction is not None
    assert prediction.seconds == pytest.approx(3.0 + 100 * per_step.seconds)
    assert prediction.borrowed is True


def test_unseen_job_with_unknown_algorithm_or_known_job_on_unknown_device_predicts_nothing() -> None:
    """Predictions and typical error are None without a known algorithm or device to predict from."""
    model = fit_runtime_model(_cpu_observations())

    assert model.per_step("missing", "unknown-algorithm", "cpu", 2, 1.0) is None
    assert model.batch("missing", "unknown-algorithm", "cpu", 2, 1.0, steps=10) is None
    assert model.per_step("job-a", "job-a-algorithm", "gpu", 2, 1.0) is None
    assert model.batch("job-a", "job-a-algorithm", "gpu", 2, 1.0, steps=10) is None
    assert model.typical_error("gpu") is None


def test_batch_is_compile_plus_steps_times_per_step() -> None:
    """A measured batch costs its job's compile time plus its steps at the predicted per-step time."""
    observations = [replace(observation, compile_seconds=3.0) for observation in _cpu_observations()]
    model = fit_runtime_model(observations)

    per_step = model.per_step("job-b", "job-b-algorithm", "cpu", 5, 4.0)
    prediction = model.batch("job-b", "job-b-algorithm", "cpu", 5, 4.0, steps=1000)

    assert per_step is not None
    assert prediction is not None
    assert prediction.seconds == pytest.approx(3.0 + 1000 * per_step.seconds)
    assert prediction.borrowed is False


def test_observations_without_chunks_produce_empty_model() -> None:
    """Plain trains alone give a model with no devices."""
    model = fit_runtime_model([_plain_train("job-a", "cpu")])

    assert model.devices == {}
    assert model.typical_error("cpu") is None

