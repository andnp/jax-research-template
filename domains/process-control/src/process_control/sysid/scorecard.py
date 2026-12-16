"""Domain-neutral scorecard metrics for closed-loop trace validation."""

from collections.abc import Sequence
from math import isfinite

import numpy as np

from process_control.sysid.fidelity import FidelityMetric


def setpoint_move_response(
    setpoint: np.ndarray,
    measurement: np.ndarray,
    valid: np.ndarray,
    move_threshold: float,
    pre_steps: int,
    post_steps: int,
    unit: str,
) -> FidelityMetric:
    """Average signed measurement change following valid setpoint moves."""
    if not isfinite(move_threshold) or move_threshold < 0.0 or pre_steps < 1 or post_steps < 1:
        raise ValueError("move threshold must be non-negative and response windows positive")
    if setpoint.ndim != 1 or measurement.shape != setpoint.shape or valid.shape != setpoint.shape:
        raise ValueError("setpoint, measurement, and validity must be matching vectors")
    starts = np.flatnonzero(np.abs(np.diff(setpoint, prepend=setpoint[0])) > move_threshold)
    responses = []
    for start in starts:
        if start < pre_steps or start + post_steps > len(setpoint):
            continue
        before = slice(start - pre_steps, start)
        after = slice(start, start + post_steps)
        if valid[before].all() and valid[after].all():
            responses.append(float(np.mean(measurement[after]) - np.mean(measurement[before])))
    return FidelityMetric("setpoint_move_response", float(np.mean(responses)) if responses else 0.0, unit, len(responses))


def cost_log_ratio(
    reference: np.ndarray,
    candidate: np.ndarray,
    valid: np.ndarray,
) -> FidelityMetric:
    """Return the mean log(candidate/reference) over positive paired costs."""
    if reference.shape != candidate.shape or valid.shape != reference.shape:
        raise ValueError("paired costs and validity must have matching shapes")
    selected = valid & np.isfinite(reference) & np.isfinite(candidate) & (reference > 0.0) & (candidate > 0.0)
    ratios = np.log(candidate[selected] / reference[selected])
    return FidelityMetric(
        "cost_log_ratio",
        float(np.mean(ratios)) if ratios.size else 0.0,
        "log ratio",
        ratios.size,
    )


def loop_statistics(
    setpoint: np.ndarray,
    measurement: np.ndarray,
    automatic: np.ndarray,
    valid: np.ndarray,
    unit: str,
) -> tuple[FidelityMetric, FidelityMetric]:
    """Summarize absolute tracking error and automatic-mode share."""
    if not (setpoint.shape == measurement.shape == automatic.shape == valid.shape):
        raise ValueError("loop signals and validity must have matching shapes")
    selected = valid & np.isfinite(setpoint) & np.isfinite(measurement)
    count = int(selected.sum())
    error = np.abs(setpoint[selected] - measurement[selected])
    automatic_share = float(np.mean(automatic[selected])) if count else 0.0
    return (
        FidelityMetric("loop_mean_absolute_error", float(error.mean()) if count else 0.0, unit, count),
        FidelityMetric("loop_automatic_share", automatic_share, "fraction", count),
    )


def dynamics_response_curve(
    response: np.ndarray,
    starts: Sequence[int],
    horizon: int,
    valid: np.ndarray,
    unit: str,
) -> tuple[FidelityMetric, ...]:
    """Average aligned post-event response at each declared step offset."""
    if response.ndim != 1 or valid.shape != response.shape or horizon < 1:
        raise ValueError("response and validity must be vectors with a positive horizon")
    values = []
    for offset in range(horizon):
        samples = [
            response[start + offset]
            for start in starts
            if 0 <= start + offset < len(response)
            and valid[start + offset]
            and np.isfinite(response[start + offset])
        ]
        values.append(FidelityMetric(f"dynamics_response_step_{offset}", float(np.mean(samples)) if samples else 0.0, unit, len(samples)))
    return tuple(values)
