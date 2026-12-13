"""Declarations for mapping historian columns onto process-control specs."""

from dataclasses import dataclass
from math import isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from process_control.sysid.resampling import ResamplingMethod


@dataclass(frozen=True, slots=True)
class TagBinding:
    """Map one historian column to one optional interface target."""

    column: str
    source_unit: str
    target: str | None = None
    target_unit: str | None = None
    scale: float = 1.0
    offset: float = 0.0
    aggregation: ResamplingMethod = ResamplingMethod.MEAN
    element_index: tuple[int, ...] | None = None
    mode: bool = False

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("historian column must not be empty")
        if not self.source_unit:
            raise ValueError("historian source_unit must not be empty")
        if self.target is None:
            if self.element_index is not None or self.target_unit is not None:
                raise ValueError("channel-only historian bindings cannot set target_unit or element_index")
        elif not self.target_unit:
            raise ValueError("targeted historian bindings require target_unit")
        if not isfinite(self.scale) or not isfinite(self.offset):
            raise ValueError("historian scale and offset must be finite")
        if self.aggregation not in (ResamplingMethod.MEAN, ResamplingMethod.LAST):
            raise ValueError("historian aggregation must be mean or last")
        if self.element_index is not None and any(index < 0 for index in self.element_index):
            raise ValueError("historian element_index must be non-negative")


@dataclass(frozen=True, slots=True)
class HistorianMap:
    """Validated time and tag mapping for one historian frame."""

    time_column: str
    sample_period: float
    bindings: tuple[TagBinding, ...]
    source_timezone: str | None = None

    def __post_init__(self) -> None:
        if not self.time_column:
            raise ValueError("historian time_column must not be empty")
        if not isfinite(self.sample_period) or self.sample_period <= 0.0:
            raise ValueError("historian sample_period must be finite and positive")
        period_ns = self.sample_period * 1_000_000_000
        if period_ns != round(period_ns):
            raise ValueError("historian sample_period must be an integer number of nanoseconds")
        if self.source_timezone == "":
            raise ValueError("historian source_timezone must not be empty")
        if self.source_timezone is not None:
            try:
                ZoneInfo(self.source_timezone)
            except ZoneInfoNotFoundError as error:
                raise ValueError(f"unknown historian source_timezone {self.source_timezone!r}") from error
        columns = tuple(binding.column for binding in self.bindings)
        if len(set(columns)) != len(columns):
            raise ValueError(f"historian columns must be unique, got {columns}")
