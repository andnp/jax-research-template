import importlib
from collections.abc import Mapping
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
    config_cls: str
    factory: str
    description: str
    provenance: Provenance
    requires_x64: bool = False


BENCHMARK_REGISTRY: tuple[BenchmarkEntry, ...] = (
    BenchmarkEntry(
        "equalization_tank",
        "process_control_benchmarks.equalization_tank",
        "EqualizationTankConfig",
        "make_equalization_environment",
        "Flow equalization",
        Provenance(ProvenanceKind.SYNTHETIC, None, "Declared equalization tank benchmark assumptions"),
    ),
)


def get_benchmark_entry(name: str) -> BenchmarkEntry:
    for entry in BENCHMARK_REGISTRY:
        if entry.name == name:
            return entry
    available = tuple(entry.name for entry in BENCHMARK_REGISTRY)
    raise ValueError(f"Unknown migrated benchmark {name!r}. Available: {available}")


def create_environment(
    entry: BenchmarkEntry,
    config_overrides: Mapping[str, object],
) -> object:
    module = importlib.import_module(entry.module)
    symbols = vars(module)
    config_factory = symbols[entry.config_cls]
    environment_factory = symbols[entry.factory]
    if not callable(config_factory) or not callable(environment_factory):
        raise TypeError(f"benchmark {entry.name!r} config and environment factories must be callable")
    config = config_factory(**config_overrides)
    return environment_factory(config=config)
