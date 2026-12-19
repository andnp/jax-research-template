"""Host-side record of what each configured parameter value rests on and what would change if it were wrong."""

from dataclasses import dataclass
from enum import StrEnum

from process_control.unit_registry import validate_unit


class EvidenceKind(StrEnum):
    """How a configured value was obtained."""

    MEASURED = "measured"
    DATASHEET = "datasheet"
    FITTED = "fitted"
    ASSUMED = "assumed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Assumption:
    """One configured parameter path with its evidence and the decision it would change."""

    path: str
    unit: str
    evidence: EvidenceKind
    source: str
    reason: str
    varies: bool
    decision_if_wrong: str
    range_basis: str | None = None
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("assumption path must not be empty")
        try:
            validate_unit(self.unit)
        except ValueError as error:
            raise ValueError(f"assumption {self.path!r}: {error}") from error
        for label, text in (
            ("source", self.source),
            ("reason", self.reason),
            ("decision_if_wrong", self.decision_if_wrong),
        ):
            if not text.strip():
                raise ValueError(f"assumption {self.path!r} needs a non-empty {label}")
        uncertain = self.varies or self.evidence in (EvidenceKind.ASSUMED, EvidenceKind.UNKNOWN)
        if uncertain and not (self.range_basis or "").strip():
            raise ValueError(f"assumption {self.path!r} is uncertain and needs a range_basis")
        if self.path in self.depends_on:
            raise ValueError(f"assumption {self.path!r} cannot depend on itself")
