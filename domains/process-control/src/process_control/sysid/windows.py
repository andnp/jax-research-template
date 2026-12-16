"""Window declarations for masked historian analysis."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from process_control.sysid.trace import UniformTrace


@dataclass(frozen=True, slots=True)
class WindowSpec:
    """Fixed-size window selection policy over a uniform trace."""

    length: int
    stride: int
    minimum_valid_share: float = 1.0

    def __post_init__(self) -> None:
        if self.length < 1 or self.stride < 1:
            raise ValueError("window length and stride must be positive")
        if not isfinite(self.minimum_valid_share) or not 0.0 <= self.minimum_valid_share <= 1.0:
            raise ValueError("minimum_valid_share must be finite and within [0, 1]")


@dataclass(frozen=True, slots=True)
class TraceWindow:
    """Half-open row bounds and validity summary for one trace window."""

    start: int
    stop: int
    valid_count: int
    total_count: int

    @property
    def valid_share(self) -> float:
        """Return the share of rows retained by the required masks."""
        return self.valid_count / self.total_count


def select_windows(
    trace: UniformTrace,
    spec: WindowSpec,
    signals: tuple[str, ...],
    masks: tuple[str, ...] = (),
) -> tuple[TraceWindow, ...]:
    """Select fixed windows meeting declared signal and row-mask coverage."""
    columns = {column.spec.name: column.offset for column in trace.schema.signals}
    unknown_signals = set(signals).difference(columns)
    if unknown_signals:
        raise ValueError(f"unknown window signals: {sorted(unknown_signals)}")
    unknown_masks = set(masks).difference(trace.arrays.masks)
    if unknown_masks:
        raise ValueError(f"unknown window masks: {sorted(unknown_masks)}")
    valid = np.asarray(trace.arrays.valid[:, [columns[name] for name in signals]])
    row_valid = np.all(valid, axis=1) if signals else np.ones(trace.n_steps, dtype=bool)
    for name in masks:
        mask = np.asarray(trace.arrays.masks[name])
        if mask.shape != (trace.n_steps,):
            raise ValueError(f"window mask {name!r} must have one value per trace row")
        row_valid &= mask
    windows: list[TraceWindow] = []
    for start in range(0, trace.n_steps - spec.length + 1, spec.stride):
        stop = start + spec.length
        count = int(np.count_nonzero(row_valid[start:stop]))
        if count / spec.length >= spec.minimum_valid_share:
            windows.append(TraceWindow(start, stop, count, spec.length))
    return tuple(windows)
