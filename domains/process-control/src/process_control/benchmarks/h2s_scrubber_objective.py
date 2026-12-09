"""Removal objectives and evaluation scenarios of the H2S scrubber benchmark."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class H2SScenario(StrEnum):
    NOMINAL = "nominal"
    LOAD_SHIFT = "load_shift"


@dataclass(frozen=True, slots=True)
class H2SScenarioContract:
    """Immutable construction-time contract for a named H₂S evaluation regime."""

    name: H2SScenario
    load_shift_step: int | None
    load_shift_multiplier: float


@dataclass(frozen=True, slots=True)
class H2SObjectiveProfile:
    """A named removal target, outlet limit, and objective provenance."""

    name: str
    target_efficiency: float
    outlet_h2s_limit_ppm: float
    efficiency_penalty_weight: float
    source: str


ARC0879C_OBJECTIVE = H2SObjectiveProfile(
    "arc0879c_85_percent",
    0.85,
    1.0,
    100.0,
    "Benchmark objective profile with an 85% threshold.",
)
DEPLOYMENT_OBJECTIVE = H2SObjectiveProfile(
    "deployment_90_percent",
    0.90,
    1.0,
    100.0,
    "Public case study reports a 90% operating target and a 90.2% median for 2025; not independent validation.",
)
HISTORICAL_OBJECTIVE = H2SObjectiveProfile(
    "historical_95_percent",
    0.95,
    1.0,
    100.0,
    "Historical benchmark configuration; not a verified operating target.",
)
H2S_OBJECTIVE_PROFILES = MappingProxyType(
    {profile.name: profile for profile in (ARC0879C_OBJECTIVE, DEPLOYMENT_OBJECTIVE, HISTORICAL_OBJECTIVE)}
)


H2S_SCENARIO_CONTRACTS = MappingProxyType({
    H2SScenario.NOMINAL: H2SScenarioContract(H2SScenario.NOMINAL, None, 1.0),
    H2SScenario.LOAD_SHIFT: H2SScenarioContract(H2SScenario.LOAD_SHIFT, 2_000, 2.0),
})
