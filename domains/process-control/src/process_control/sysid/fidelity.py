"""Ground-truth fidelity check declarations and results."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Rule1Tolerance:
    """Measured absolute and relative error limits for one signal."""

    signal: str
    absolute: float
    relative: float

    def __post_init__(self) -> None:
        if not self.signal:
            raise ValueError("Rule 1 signal must not be empty")
        if not all(isfinite(value) and value >= 0.0 for value in (self.absolute, self.relative)):
            raise ValueError("Rule 1 tolerances must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class BlockCheckSpec:
    """Named Rule 1 tolerances applied to each selected trace block."""

    tolerances: tuple[Rule1Tolerance, ...]

    def __post_init__(self) -> None:
        names = tuple(item.signal for item in self.tolerances)
        if not names or len(set(names)) != len(names):
            raise ValueError("Rule 1 signals must be non-empty and unique")


@dataclass(frozen=True, slots=True)
class BlockCheckResult:
    """Measured Rule 1 errors for one named signal block."""

    signal: str
    valid_count: int
    maximum_absolute_error: float
    maximum_relative_error: float
    passed: bool
