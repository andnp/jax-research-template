"""Window declarations for masked historian analysis."""

from dataclasses import dataclass
from math import isfinite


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
