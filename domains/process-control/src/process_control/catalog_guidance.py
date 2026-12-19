"""Typed pre-instantiation guidance declared beside each unit type."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class PhysicalDomain:
    lower: float | None = None
    lower_inclusive: bool = False
    upper: float | None = None
    upper_inclusive: bool = False

    def __post_init__(self) -> None:
        if self.lower is None and self.lower_inclusive or self.upper is None and self.upper_inclusive:
            raise ValueError("unbounded domain endpoints cannot be inclusive")
        if self.lower is not None and not isfinite(self.lower):
            raise ValueError("physical domain lower bound must be finite")
        if self.upper is not None and not isfinite(self.upper):
            raise ValueError("physical domain upper bound must be finite")
        if self.lower is None and self.upper is None:
            raise ValueError("an unknown physical domain must be represented by None")
        if self.lower is not None and self.upper is not None:
            if self.lower > self.upper or self.lower == self.upper and not (self.lower_inclusive and self.upper_inclusive):
                raise ValueError("physical domain bounds must describe a nonempty interval")

    def describe(self, path: str) -> str:
        if self.lower is None:
            assert self.upper is not None
            return f"-∞ < {path} {'<=' if self.upper_inclusive else '<'} {self.upper:g}"
        lower = f"{self.lower:g} {'<=' if self.lower_inclusive else '<'} {path}"
        if self.upper is None:
            return f"{lower} < +∞"
        return f"{lower} {'<=' if self.upper_inclusive else '<'} {self.upper:g}"


@dataclass(frozen=True, slots=True)
class CatalogParameterGuidance:
    path: str
    quantity: str
    unit: str | None
    physical_domain: PhysicalDomain | None
    physical_domain_reason: str
    unit_reason: str | None = None
    equipment_operating_limits: str | None = None
    study_search_bounds: str | None = None

    def __post_init__(self) -> None:
        if not self.path or not self.quantity or not self.physical_domain_reason:
            raise ValueError("catalog parameter path, quantity and physical-domain reason must not be empty")
        if self.unit == "":
            raise ValueError("catalog parameter unit must be explicit dimensionless or None when undeclared")
        if self.unit is None and not self.unit_reason:
            raise ValueError("a catalog parameter without a unit needs a reason")


@dataclass(frozen=True, slots=True)
class UnitGuidance:
    required_connections: str
    port_configuration: str
    example: str
    example_inlet_ports: tuple[str, ...]
    example_outlet_ports: tuple[str, ...]
    parameters: tuple[CatalogParameterGuidance, ...] = ()
