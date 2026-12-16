"""Fit the runtime model that predicts a batch's wall time from observed chunks."""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter

import numpy as np

from research_runner.observations import Observation

ALPHA_PRIOR = 1.0
PRIOR_WEIGHT = 0.3
BETA_PRIOR = {"cpu": 0.1}
BETA_PRIOR_WEIGHT = 1.0
_BETA_GRID = np.linspace(0.0, 0.5, 101)


@dataclass(frozen=True)
class DeviceFit:
    """The width and contention curves of one device, with each job's cost on it."""

    alpha: float
    beta: float
    log_costs: Mapping[str, float]
    compile_seconds: Mapping[str, float]
    algorithms: Mapping[str, str]
    log_residuals: tuple[float, ...]


@dataclass(frozen=True)
class Prediction:
    """A predicted time, marked when it borrows the cost of other jobs."""

    seconds: float
    borrowed: bool


@dataclass(frozen=True)
class RuntimeModel:
    """Per-device fits from which batch durations are predicted."""

    devices: Mapping[str, DeviceFit]

    def per_step(self, job: str, algorithm: str, device: str, width: int, load: float) -> Prediction | None:
        """Predict the steady seconds per step of one call of `width` runs under host load `load`."""
        fit = self.devices.get(device)
        if fit is None:
            return None
        sources = _cost_sources(fit, job, algorithm)
        if not sources:
            return None
        log_cost = statistics.fmean(fit.log_costs[source] for source in sources)
        seconds = math.exp(log_cost) * width**fit.alpha * _contention(fit.beta, load)
        return Prediction(seconds=seconds, borrowed=job not in fit.log_costs)

    def batch(self, job: str, algorithm: str, device: str, width: int, load: float, steps: int) -> Prediction | None:
        """Predict the compile time plus the steady time of `steps` steps."""
        per_step = self.per_step(job, algorithm, device, width, load)
        if per_step is None:
            return None
        fit = self.devices[device]
        sources = _cost_sources(fit, job, algorithm)
        compile_seconds = statistics.median(fit.compile_seconds[source] for source in sources)
        return Prediction(seconds=compile_seconds + steps * per_step.seconds, borrowed=per_step.borrowed)

    def typical_error(self, device: str) -> float | None:
        """Return the median factor by which a fitted time misses its observation."""
        fit = self.devices.get(device)
        if fit is None or not fit.log_residuals:
            return None
        return math.exp(statistics.median([abs(residual) for residual in fit.log_residuals]))


def steady_seconds_per_step(observation: Observation) -> float | None:
    """Return the per-step time of one call, leaving out the first chunk's warm-up."""
    if observation.chunk_steps is None or not observation.chunk_seconds:
        return None
    steady = observation.chunk_seconds[1:] if len(observation.chunk_seconds) >= 2 else observation.chunk_seconds
    return statistics.median(steady) / observation.chunk_steps


def fit_runtime_model(observations: Sequence[Observation]) -> RuntimeModel:
    """Fit each device that has usable observations; other devices are absent from the model."""
    rows_by_device: dict[str, list[tuple[Observation, float]]] = {}
    for observation in observations:
        per_step = steady_seconds_per_step(observation)
        if per_step is not None:
            rows_by_device.setdefault(observation.device, []).append((observation, per_step))
    return RuntimeModel(
        devices={device: _fit_device(device, rows) for device, rows in rows_by_device.items()},
    )


def _fit_device(device: str, rows: list[tuple[Observation, float]]) -> DeviceFit:
    # Each device has its own curves, so every device is fitted alone and never shares rows with another.
    jobs = sorted({observation.job for observation, _ in rows})
    job_index = {job: index for index, job in enumerate(jobs)}
    design = np.zeros((len(rows) + 1, len(jobs) + 1))
    for row, (observation, _) in enumerate(rows):
        design[row, job_index[observation.job]] = 1.0
        design[row, -1] = math.log(observation.width)
    design[-1, -1] = PRIOR_WEIGHT
    log_times = np.array([math.log(per_step) for _, per_step in rows])
    loads = np.array([_effective_load(observation.mean_load) for observation, _ in rows])
    beta_prior = BETA_PRIOR.get(device, 0.0)

    _, beta, theta = min(
        (_solve(design, log_times, loads, float(beta), beta_prior) for beta in _BETA_GRID),
        key=itemgetter(0),
    )
    targets = log_times - np.log1p(beta * (loads - 1.0))
    residuals = design[:-1] @ theta - targets[: len(rows)]
    compile_by_job: dict[str, list[float]] = {}
    for observation, _ in rows:
        compile_by_job.setdefault(observation.job, []).append(observation.compile_seconds)
    algorithms = {observation.job: observation.algorithm for observation, _ in sorted(rows, key=_recorded_at)}
    return DeviceFit(
        alpha=float(theta[-1]),
        beta=beta,
        log_costs={job: float(theta[index]) for job, index in job_index.items()},
        compile_seconds={job: statistics.median(seconds) for job, seconds in compile_by_job.items()},
        algorithms=algorithms,
        log_residuals=tuple(float(residual) for residual in residuals),
    )


def _recorded_at(row: tuple[Observation, float]) -> str:
    return row[0].recorded_at


def _cost_sources(fit: DeviceFit, job: str, algorithm: str) -> list[str]:
    """The jobs whose measured cost predicts `job`: itself if measured, else the jobs of its algorithm."""
    if job in fit.log_costs:
        return [job]
    return [other for other, other_algorithm in fit.algorithms.items() if other_algorithm == algorithm]


def _solve(
    design: np.ndarray,
    log_times: np.ndarray,
    loads: np.ndarray,
    beta: float,
    beta_prior: float,
) -> tuple[float, float, np.ndarray]:
    """Solve the log-linear system for one contention value, penalised by the prior on beta."""
    targets = np.append(log_times - np.log1p(beta * (loads - 1.0)), PRIOR_WEIGHT * ALPHA_PRIOR)
    theta = np.linalg.lstsq(design, targets, rcond=None)[0]
    residual = design @ theta - targets
    error = float(residual @ residual) + BETA_PRIOR_WEIGHT * (beta - beta_prior) ** 2
    return error, beta, theta


def _effective_load(mean_load: float | None) -> float:
    return 1.0 if mean_load is None else max(mean_load, 1.0)


def _contention(beta: float, load: float) -> float:
    return 1.0 + beta * (max(load, 1.0) - 1.0)
