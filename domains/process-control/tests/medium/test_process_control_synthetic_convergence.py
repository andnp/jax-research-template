"""Matched-start integration-order checks for synthetic registered plants."""

from collections.abc import Mapping
from dataclasses import replace
from math import log2
from typing import Protocol, runtime_checkable

import jax
import numpy as np
import pytest
from process_control.integration import Integrator
from process_control.model import Handle
from process_control_benchmarks.anaerobic_digester.environment import AnaerobicDigesterEnvironment
from process_control_benchmarks.chlorine.environment import ChlorineEnvironment
from process_control_benchmarks.combined_np.environment import CombinedNPEnvironment
from process_control_benchmarks.dewatering.environment import DewateringEnvironment
from process_control_benchmarks.drinking_water_train.environment import DrinkingWaterTrainEnvironment
from process_control_benchmarks.environment import Environment
from process_control_benchmarks.equalization_tank import EqualizationTankEnvironment
from process_control_benchmarks.membrane_fouling.environment import MembraneFoulingEnvironment
from process_control_benchmarks.ph_neutralization.environment import PhNeutralizationEnvironment
from process_control_benchmarks.registry import (
    BENCHMARK_REGISTRY,
    BenchmarkEntry,
    ProvenanceKind,
    create_environment,
)
from process_control_benchmarks.reject_water.environment import RejectWaterEnvironment

SYNTHETIC_BENCHMARKS = tuple(
    entry for entry in BENCHMARK_REGISTRY if entry.provenance.kind == ProvenanceKind.SYNTHETIC
)
MATCHED_STARTS = 8
SYNTHETIC_ENVIRONMENT_CLASSES = (
    ChlorineEnvironment,
    PhNeutralizationEnvironment,
    RejectWaterEnvironment,
    MembraneFoulingEnvironment,
    DrinkingWaterTrainEnvironment,
    EqualizationTankEnvironment,
    DewateringEnvironment,
    AnaerobicDigesterEnvironment,
    CombinedNPEnvironment,
)
OBSERVATION_SIGNALS = {
    "chlorine": ("realized_dose", "residual", "target_residual", "flow"),
    "ph_neutralization": ("ph_1", "ph_2", "flow", "pump_1", "pump_2"),
    "reject_water": ("nh4", "tank_volume", "time_of_day", "main_flow", "reject_flow", "flow_change"),
    "membrane_fouling": ("tmp", "permeate_flow", "air_scour", "backwash_age", "feed_tss", "demand", "cip_remaining"),
    "drinking_water_train": ("raw_turbidity", "post_coag_tss", "tmp", "permeate_flow", "chlorine", "backwash_age", "coagulant_dose", "inflow"),
    "equalization_tank": ("level", "outlet_flow", "inlet_flow", "target_level_error"),
    "dewatering": ("dryness", "filtrate_tss", "throughput", "polymer_dose", "tank_tss", "tank_volume"),
    "anaerobic_digester": ("biogas", "methane_fraction", "vfa", "ph", "temperature", "feed_cod", "alkalinity"),
    "combined_np": ("po4", "nh4", "no3", "anaerobic_po4", "aerobic_do", "pha_pao_ratio", "flow", "iron_dose", "carbon_dose"),
}
SENSOR_ACCURACY = {
    "chlorine": {
        1: (0.02, 1 / 16, "domains/process-control/src/process_control_benchmarks/chlorine/config.py:37"),
        3: (0.5, 1 / 100, "domains/process-control/src/process_control_benchmarks/chlorine/config.py:39"),
    },
    "ph_neutralization": {
        0: (0.05, 1 / 14, "domains/process-control/src/process_control_benchmarks/ph_neutralization/config.py:58"),
        1: (0.05, 1 / 14, "domains/process-control/src/process_control_benchmarks/ph_neutralization/config.py:58"),
        2: (1.0, 1 / 120, "domains/process-control/src/process_control_benchmarks/ph_neutralization/config.py:59"),
    },
    "reject_water": {
        0: (0.5, 1 / 85.17209302325581, "domains/process-control/src/process_control_benchmarks/reject_water/config.py:41")
    },
    "membrane_fouling": {0: (500.0, 1 / 200_000, "domains/process-control/src/process_control_benchmarks/membrane_fouling/config.py:37")},
    "drinking_water_train": {
        2: (500.0, 1 / 400_000, "domains/process-control/src/process_control_benchmarks/drinking_water_train/config.py:45"),
        4: (0.05, 1 / 5, "domains/process-control/src/process_control_benchmarks/drinking_water_train/config.py:47"),
    },
    "equalization_tank": {0: (0.02, 1 / 5, "domains/process-control/src/process_control_benchmarks/equalization_tank.py:72")},
    "dewatering": {
        0: (0.005, 1 / 0.3, "domains/process-control/src/process_control_benchmarks/dewatering/config.py:35"),
        1: (10.0, 1 / 18_000, "domains/process-control/src/process_control_benchmarks/dewatering/config.py:32"),
    },
    "anaerobic_digester": {
        0: (50.0, 1 / 22_400, "domains/process-control/src/process_control_benchmarks/anaerobic_digester/config.py:25"),
        2: (20.0, 1 / 1_000, "domains/process-control/src/process_control_benchmarks/anaerobic_digester/config.py:21"),
        3: (0.05, 1 / 9, "domains/process-control/src/process_control_benchmarks/anaerobic_digester/config.py:23"),
        5: (1_000.0, 1 / 50_000, "domains/process-control/src/process_control_benchmarks/anaerobic_digester/config.py:28"),
        6: (50.0, 1 / 5_000, "domains/process-control/src/process_control_benchmarks/anaerobic_digester/config.py:27"),
    },
    "combined_np": {
        0: (0.1, 1 / 10, "domains/process-control/src/process_control_benchmarks/combined_np/config.py:31"),
        1: (0.3, 1 / 35, "domains/process-control/src/process_control_benchmarks/combined_np/config.py:32"),
        2: (0.3, 1 / 20, "domains/process-control/src/process_control_benchmarks/combined_np/config.py:33"),
        3: (0.1, 1 / 30, "domains/process-control/src/process_control_benchmarks/combined_np/config.py:31"),
    },
}
OBSERVATION_SOURCES = {
    "chlorine": "domains/process-control/src/process_control_benchmarks/chlorine/environment.py:217",
    "ph_neutralization": "domains/process-control/src/process_control_benchmarks/ph_neutralization/environment.py:222",
    "reject_water": "domains/process-control/src/process_control_benchmarks/reject_water/environment.py:179",
    "membrane_fouling": "domains/process-control/src/process_control_benchmarks/membrane_fouling/environment.py:238",
    "drinking_water_train": "domains/process-control/src/process_control_benchmarks/drinking_water_train/environment.py:260",
    "equalization_tank": "domains/process-control/src/process_control_benchmarks/equalization_tank.py:703",
    "dewatering": "domains/process-control/src/process_control_benchmarks/dewatering/environment.py:194",
    "anaerobic_digester": "domains/process-control/src/process_control_benchmarks/anaerobic_digester/environment.py:176",
    "combined_np": "domains/process-control/src/process_control_benchmarks/combined_np/environment.py:209",
}


@runtime_checkable
class _ValidationState(Protocol):
    handle: Handle


def _plant_groups(plant: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Flatten each plant node independently so order is checked per state group."""
    groups: dict[str, np.ndarray] = {}
    for name, state in plant.items():
        leaves = [
            np.asarray(leaf, dtype=np.float64).reshape((np.asarray(leaf).shape[0], -1))
            for leaf in jax.tree.leaves(state)
        ]
        groups[name] = np.concatenate(leaves, axis=1)
    return groups


def _make_environment(entry: BenchmarkEntry, integrator: Integrator, substeps: int):
    environment = create_environment(entry, {})
    assert isinstance(environment, SYNTHETIC_ENVIRONMENT_CLASSES)
    model = replace(environment.model, integrator=integrator, substeps=substeps)
    configured = replace(environment, model=model)
    return configured


def _matched_starts(
    entry: BenchmarkEntry, substeps: int
) -> tuple[_ValidationState, jax.Array, jax.Array, jax.Array]:
    environment = _make_environment(entry, "rk4", substeps)
    assert isinstance(environment, Environment)
    params = environment.default_params()
    action = (environment.action_space.low + environment.action_space.high) / 2
    _, initial_state = environment.reset(jax.random.PRNGKey(31), params)
    assert isinstance(initial_state, _ValidationState)
    keys = jax.random.split(jax.random.PRNGKey(33), MATCHED_STARTS)

    def advance(state: _ValidationState, key: jax.Array) -> tuple[_ValidationState, tuple[_ValidationState, jax.Array]]:
        _, next_state, _, _, info = environment.step(key, state, action, params)
        assert isinstance(next_state, _ValidationState)
        return next_state, (next_state, info["transitions"])

    def run(state: _ValidationState) -> tuple[_ValidationState, tuple[_ValidationState, jax.Array]]:
        return jax.lax.scan(advance, state, keys)

    _, (starts, transitions) = jax.jit(run)(initial_state)
    return starts, transitions, keys, action


def _advance_starts(
    entry: BenchmarkEntry,
    integrator: Integrator,
    substeps: int,
    starts: _ValidationState,
    keys: jax.Array,
    action: jax.Array,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    environment = _make_environment(entry, integrator, substeps)
    assert isinstance(environment, Environment)
    params = environment.default_params()

    def advance(state: _ValidationState, key: jax.Array) -> tuple[object, jax.Array, jax.Array, jax.Array]:
        observation, next_state, _, _, info = environment.step(key, state, action, params)
        assert isinstance(next_state, _ValidationState)
        return next_state.handle._state.plant, observation, info["transitions"], info["integration_status"]

    plants, observations, transitions, statuses = jax.jit(jax.vmap(advance))(starts, keys)
    return _plant_groups(plants), np.asarray(observations), np.asarray(transitions), np.asarray(statuses)


@pytest.mark.parametrize(
    "entry",
    SYNTHETIC_BENCHMARKS,
    ids=lambda entry: entry.name,
)
def test_synthetic_configured_integrator_has_its_theoretical_order(entry: BenchmarkEntry) -> None:
    """Matched-start local errors follow the configured scheme's order.

    PM review 3 sets a one-sided p >= p_theory - 0.5 criterion, so superconvergence
    passes. If h/2 or h/4 error is within 10 times the RK4 fine-reference floor,
    that refinement cannot measure order. Each observed signal's configured-h
    error must stay below one quarter of its declared sensor noise or resolution,
    keeping integration error well below measurement error. Signals without
    either declaration use their own 10× RK4 floor. Eight boundary starts provide N.
    """
    with jax.enable_x64(entry.requires_x64):
        original = create_environment(entry, {})
        assert isinstance(original, SYNTHETIC_ENVIRONMENT_CLASSES)
        method = original.model.integrator
        base_substeps = original.model.substeps
        fine_substeps = max(128, base_substeps * 16)
        starts, path_transitions, keys, action = _matched_starts(entry, fine_substeps)
        coarse, coarse_observations, coarse_events, coarse_status = _advance_starts(
            entry, method, base_substeps, starts, keys, action
        )
        half, _, half_events, half_status = _advance_starts(
            entry, method, base_substeps * 2, starts, keys, action
        )
        quarter, _, quarter_events, quarter_status = _advance_starts(
            entry, method, base_substeps * 4, starts, keys, action
        )
        reference, reference_observations, reference_events, reference_status = _advance_starts(
            entry, "rk4", fine_substeps * 2, starts, keys, action
        )
        reference_half, reference_half_observations, reference_half_events, reference_half_status = _advance_starts(
            entry, "rk4", fine_substeps, starts, keys, action
        )

    for statuses in (coarse_status, half_status, quarter_status, reference_status, reference_half_status):
        assert np.all(statuses == 0), (entry.name, statuses)
    event_mask = np.logical_or.reduce(
        (np.asarray(path_transitions) > 0, coarse_events > 0, half_events > 0, quarter_events > 0,
         reference_events > 0, reference_half_events > 0)
    )
    valid_starts = ~event_mask
    assert np.any(valid_starts), entry.name

    for index, signal in enumerate(OBSERVATION_SIGNALS[entry.name]):
        configured_error = float(
            np.percentile(
                np.abs(coarse_observations[:, index] - reference_observations[:, index])[valid_starts], 95
            )
        )
        sensor_accuracy = SENSOR_ACCURACY.get(entry.name, {}).get(index)
        if sensor_accuracy is None:
            fine_floor = float(
                np.percentile(
                    np.abs(reference_half_observations[:, index] - reference_observations[:, index])[valid_starts],
                    95,
                )
            )
            roundoff_floor = np.finfo(reference_observations.dtype).eps * max(
                1.0, float(np.percentile(np.abs(reference_observations[valid_starts, index]), 95))
            )
            limit = 10.0 * max(fine_floor, roundoff_floor)
            citation = OBSERVATION_SOURCES[entry.name]
        else:
            noise_std, observation_scale, citation = sensor_accuracy
            limit = 0.25 * noise_std * observation_scale
        assert configured_error <= limit, (
            entry.name,
            signal,
            configured_error,
            limit,
            citation,
        )

    expected_order = 1 if method == "euler" else 4
    groups = set(reference)
    assert groups == set(coarse) == set(half) == set(quarter) == set(reference_half)
    for group in sorted(groups):
        ref = reference[group]
        ref_floor = float(np.percentile(np.linalg.norm(reference_half[group] - ref, axis=1)[valid_starts], 95))
        roundoff_floor = np.finfo(ref.dtype).eps * max(1.0, float(np.percentile(np.linalg.norm(ref[valid_starts], axis=1), 95)))
        floor = max(ref_floor, roundoff_floor)
        errors = [
            float(np.percentile(np.linalg.norm(candidate[group] - ref, axis=1)[valid_starts], 95))
            for candidate in (coarse, half, quarter)
        ]
        floor_limit = 10.0 * floor
        if errors[1] <= floor_limit or errors[2] <= floor_limit:
            continue
        observed_orders = (log2(errors[0] / errors[1]), log2(errors[1] / errors[2]))
        assert all(order >= expected_order - 0.5 for order in observed_orders), (
            entry.name,
            group,
            observed_orders,
            errors,
            floor,
        )
