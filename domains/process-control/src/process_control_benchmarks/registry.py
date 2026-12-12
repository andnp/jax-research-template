from dataclasses import dataclass
from enum import StrEnum


class ProvenanceKind(StrEnum):
    PUBLISHED_REFERENCE_PLANT = "published_reference_plant"
    IDENTIFIED_REAL_PLANT = "identified_real_plant"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class Provenance:
    kind: ProvenanceKind
    citation: str | None
    constants_source: str


@dataclass(frozen=True)
class BenchmarkEntry:
    name: str
    module: str
    factory: str
    description: str
    provenance: Provenance
    requires_x64: bool = False


BENCHMARK_REGISTRY: tuple[BenchmarkEntry, ...] = ()


def get_benchmark_entry(name: str) -> BenchmarkEntry:
    for entry in BENCHMARK_REGISTRY:
        if entry.name == name:
            return entry
    available = tuple(entry.name for entry in BENCHMARK_REGISTRY)
    raise ValueError(f"Unknown migrated benchmark {name!r}. Available: {available}")
