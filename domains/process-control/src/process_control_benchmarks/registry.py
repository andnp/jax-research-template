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
        "chlorine",
        "process_control_benchmarks.chlorine.environment",
        "ChlorineBenchmarkConfig",
        "make_chlorine_environment",
        "Synthetic staged chlorine contact basin with direct or supervisory dose control",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed basin, influent, pump, sensor, and reward values; cited reduced-order demand and decay equations",
        ),
    ),
    BenchmarkEntry(
        "ph_neutralization",
        "process_control_benchmarks.ph_neutralization.environment",
        "PhNeutralizationConfig",
        "make_ph_neutralization_environment",
        "Two-stage pH neutralisation with carbonate equilibrium and NaOH dosing",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed pH benchmark geometry, influent, pumps, sensors, and reward; carbonate constants from the SDK aqueous registry",
        ),
    ),
    BenchmarkEntry(
        "reject_water",
        "process_control_benchmarks.reject_water.environment",
        "RejectWaterConfig",
        "make_reject_water_environment",
        "Reject-water return timing to a nitrifying plant",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed main-plant flow, tank, pump, analyzer and reward values; centrate ammonia from Fux and Siegrist "
            "(2004), BSM1 aerobic volume and ASM1 half-saturation, calibrated maximum nitrification rate",
        ),
    ),
    BenchmarkEntry(
        "membrane_fouling",
        "process_control_benchmarks.membrane_fouling.environment",
        "MembraneFoulingConfig",
        "make_membrane_fouling_environment",
        "Synthetic membrane fouling filtration control",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed membrane operating envelope, feed, fouling coefficients, sensors, and costs; membrane equations cite literature",
        ),
    ),
    BenchmarkEntry(
        "drinking_water_train",
        "process_control_benchmarks.drinking_water_train.environment",
        "DrinkingWaterTrainConfig",
        "make_drinking_water_environment",
        "Synthetic drinking-water coagulation, membrane filtration, and chlorine contact train",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed water profile, train sizing, treatment response, sensors, and reward; cited equations do not validate benchmark values",
        ),
    ),
    BenchmarkEntry(
        "equalization_tank",
        "process_control_benchmarks.equalization_tank",
        "EqualizationTankConfig",
        "make_equalization_environment",
        "Flow equalization",
        Provenance(ProvenanceKind.SYNTHETIC, None, "Declared equalization tank benchmark assumptions"),
    ),
    BenchmarkEntry(
        "dewatering",
        "process_control_benchmarks.dewatering.environment",
        "DewateringConfig",
        "make_dewatering_environment",
        "Synthetic sludge dewatering belt-press control",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed press response, tank, influent, analyzer, and reward values; Kholisa et al. (2018) "
            "motivates response dependencies but equations and constants are synthetic assumptions",
        ),
    ),
    BenchmarkEntry(
        "anaerobic_digester",
        "process_control_benchmarks.anaerobic_digester.environment",
        "AnaerobicDigesterConfig",
        "make_anaerobic_digester_environment",
        "Synthetic reduced-order anaerobic digester control (not ADM1)",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Reduced-order digestion equations and benchmark parameters are synthetic; cited sources support only "
            "carbonate chemistry, gas constants, Buswell stoichiometry, and the sludge substrate formula",
        ),
    ),
    BenchmarkEntry(
        "combined_np",
        "process_control_benchmarks.combined_np.environment",
        "CombinedNPConfig",
        "make_combined_np_environment",
        "Synthetic ASM2d combined nitrogen and phosphorus control",
        Provenance(
            ProvenanceKind.SYNTHETIC,
            None,
            "Assumed influent profile, reactor volumes, recycle ratios, dosing ranges, electricity prices and compliance fines; "
            "ASM2d kinetics, Szabó et al. (2008)/WEF ferric chemistry, and Alex et al. (2008) BSM1 energy coefficients",
        ),
    ),
    BenchmarkEntry(
        "h2s_scrubber",
        "process_control_benchmarks.h2s_scrubber.environment",
        "H2SScrubberConfig",
        "make_h2s_scrubber_environment",
        "Identified hydrogen sulfide scrubber control",
        Provenance(
            ProvenanceKind.IDENTIFIED_REAL_PLANT,
            "015 H2S calibration, r1",
            "r1 parameters identified from the scrubber operating historian; validation does not imply zero replay error",
        ),
    ),
    BenchmarkEntry(
        "bsm1",
        "process_control_benchmarks.bsm1.environment",
        "BSM1Config",
        "make_bsm1_environment",
        "Published BSM1 activated sludge plant (ASM1, layered settler)",
        Provenance(
            ProvenanceKind.PUBLISHED_REFERENCE_PLANT,
            "Alex et al. (2008), Benchmark Simulation Model no. 1",
            "Published BSM1 plant, influent, controller and performance references",
        ),
        requires_x64=True,
    ),
    BenchmarkEntry(
        "bsm1_avn",
        "process_control_benchmarks.bsm1_avn.environment",
        "BSM1AvNConfig",
        "make_bsm1_avn_environment",
        "Published BSM1 plant layout with ASMG1 AvN biology and carbon control",
        Provenance(
            ProvenanceKind.PUBLISHED_REFERENCE_PLANT,
            "Alex et al. (2008), Benchmark Simulation Model no. 1; Guo (2014), ASMG1",
            "BSM1 reactor volumes, recycles, settler and aeration; ASMG1 biology, gas exchanges and AvN compliance are explicit benchmark extensions",
        ),
        requires_x64=True,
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
