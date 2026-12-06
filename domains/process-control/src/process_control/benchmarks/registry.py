"""Metadata and lookup helpers for process-control benchmarks."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass

import jax

from process_control.control_slots.action_space import ActionSpace


@dataclass(frozen=True)
class BenchmarkEntry:
    name: str
    module: str
    config_cls: str
    make_fn: str
    description: str
    requires_x64: bool = False


BENCHMARK_REGISTRY: tuple[BenchmarkEntry, ...] = (
    BenchmarkEntry(
        "chlorine",
        "process_control.benchmarks.chlorine",
        "ChlorineBenchmarkConfig",
        "make_chlorine_benchmark",
        "Chlorine residual control",
    ),
    BenchmarkEntry(
        "ph_neutralization",
        "process_control.benchmarks.ph_neutralization",
        "PhNeutralizationBenchmarkConfig",
        "make_ph_neutralization_benchmark",
        "Two-stage pH neutralisation (NaOH dose per stage)",
    ),
    BenchmarkEntry(
        "equalization_tank",
        "process_control.benchmarks.equalization_tank",
        "EqualizationTankBenchmarkConfig",
        "make_equalization_tank_benchmark",
        "Flow equalization",
    ),
    BenchmarkEntry(
        "bsm1",
        "process_control.benchmarks.bsm1",
        "BSM1Config",
        "make_bsm1_benchmark",
        "BSM1 activated sludge plant (ASM1, layered settler)",
        requires_x64=True,
    ),
    BenchmarkEntry(
        "bsm1_avn",
        "process_control.benchmarks.bsm1_avn",
        "BSM1AvNBenchmarkConfig",
        "make_bsm1_avn_benchmark",
        "BSM1 activated-sludge AvN control with ASMG1 biology",
        requires_x64=True,
    ),
    BenchmarkEntry(
        "h2s_scrubber",
        "process_control.benchmarks.h2s_scrubber",
        "H2SScrubberConfig",
        "make_h2s_scrubber_benchmark",
        "H₂S scrubber control",
    ),
    BenchmarkEntry(
        "dewatering",
        "process_control.benchmarks.dewatering",
        "DewateringConfig",
        "make_dewatering_benchmark",
        "Sludge dewatering",
    ),
    BenchmarkEntry(
        "membrane_fouling",
        "process_control.benchmarks.membrane_fouling",
        "MembraneFoulingConfig",
        "make_membrane_fouling_benchmark",
        "Membrane fouling control",
    ),
    BenchmarkEntry(
        "anaerobic_digester",
        "process_control.benchmarks.anaerobic_digester",
        "AnaerobicDigesterConfig",
        "make_anaerobic_digester_benchmark",
        "Anaerobic digester",
    ),
    BenchmarkEntry(
        "reject_water",
        "process_control.benchmarks.reject_water",
        "RejectWaterConfig",
        "make_reject_water_benchmark",
        "Reject water management",
    ),
    BenchmarkEntry(
        "drinking_water_train",
        "process_control.benchmarks.drinking_water_train",
        "DrinkingWaterTrainConfig",
        "make_drinking_water_train_benchmark",
        "Drinking water treatment train",
    ),
    BenchmarkEntry(
        "combined_np",
        "process_control.benchmarks.combined_np",
        "CombinedNPConfig",
        "make_combined_np_benchmark",
        "Combined N+P control",
    ),
)


def get_benchmark_entry(name: str) -> BenchmarkEntry:
    for entry in BENCHMARK_REGISTRY:
        if entry.name == name:
            return entry
    available = [entry.name for entry in BENCHMARK_REGISTRY]
    raise ValueError(f"Unknown benchmark '{name}'. Available: {available}")


def get_observation_dim(reset_fn: Callable[[jax.Array], tuple[object, jax.Array]]) -> int:
    """Derive the flattened observation width from a benchmark reset function."""
    shape = jax.eval_shape(reset_fn, jax.random.key(0))[1]
    return shape.shape[0]


def get_action_space(entry: BenchmarkEntry, config: object) -> ActionSpace:
    module = importlib.import_module(entry.module)
    module_symbols = vars(module)
    if entry.name == "bsm1":
        return module_symbols["bsm1_action_space"](config)
    if entry.name == "bsm1_avn":
        return module_symbols["_avn_action_space"](config)
    return module_symbols["get_action_space"](config)


def get_action_dim(entry: BenchmarkEntry, config: object) -> int:
    return len(get_action_space(entry, config).actions)


def get_action_bounds(
    entry: BenchmarkEntry,
    config: object,
) -> tuple[jax.Array, jax.Array]:
    space = get_action_space(entry, config)
    return space.low, space.high
