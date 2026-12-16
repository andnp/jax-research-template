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
from process_control_benchmarks.dewatering.config import DewateringConfig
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
KNOWN_ORDER_FAILURES = {
    "chlorine": "segment_0 configured-h error 0.003306 exceeds 10x fine floor 0.00003129 when h/2 and h/4 are floor-limited",
}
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
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    environment = _make_environment(entry, integrator, substeps)
    assert isinstance(environment, Environment)
    params = environment.default_params()

    def advance(state: _ValidationState, key: jax.Array) -> tuple[object, jax.Array, jax.Array]:
        _, next_state, _, _, info = environment.step(key, state, action, params)
        assert isinstance(next_state, _ValidationState)
        return next_state.handle._state.plant, info["transitions"], info["integration_status"]

    plants, transitions, statuses = jax.jit(jax.vmap(advance))(starts, keys)
    return _plant_groups(plants), np.asarray(transitions), np.asarray(statuses)


@pytest.mark.parametrize(
    "entry",
    tuple(
        pytest.param(entry, marks=pytest.mark.xfail(strict=True, reason=KNOWN_ORDER_FAILURES[entry.name]))
        if entry.name in KNOWN_ORDER_FAILURES
        else pytest.param(entry)
        for entry in SYNTHETIC_BENCHMARKS
    ),
    ids=lambda entry: entry.name,
)
def test_synthetic_configured_integrator_has_its_theoretical_order(entry: BenchmarkEntry) -> None:
    """Matched-start local errors follow the configured scheme's order.

    PM review 3 sets a one-sided p >= p_theory - 0.5 criterion, so superconvergence
    passes. If h/2 or h/4 error is within 10 times the RK4 fine-reference floor,
    that refinement cannot measure order; configured-h error must also be within
    that absolute-accuracy threshold. This floor rule prevents roundoff-limited
    refinements from failing otherwise accurate plants. Eight boundary starts
    provide N.
    """
    with jax.enable_x64(entry.requires_x64):
        original = create_environment(entry, {})
        assert isinstance(original, SYNTHETIC_ENVIRONMENT_CLASSES)
        method = original.model.integrator
        base_substeps = original.model.substeps
        fine_substeps = max(128, base_substeps * 16)
        starts, path_transitions, keys, action = _matched_starts(entry, fine_substeps)
        coarse, coarse_events, coarse_status = _advance_starts(entry, method, base_substeps, starts, keys, action)
        half, half_events, half_status = _advance_starts(entry, method, base_substeps * 2, starts, keys, action)
        quarter, quarter_events, quarter_status = _advance_starts(entry, method, base_substeps * 4, starts, keys, action)
        reference, reference_events, reference_status = _advance_starts(
            entry, "rk4", fine_substeps * 2, starts, keys, action
        )
        reference_half, reference_half_events, reference_half_status = _advance_starts(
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
            assert errors[0] <= floor_limit, (entry.name, group, errors, floor_limit)
            continue
        observed_orders = (log2(errors[0] / errors[1]), log2(errors[1] / errors[2]))
        assert all(order >= expected_order - 0.5 for order in observed_orders), (
            entry.name,
            group,
            observed_orders,
            errors,
            floor,
        )


@pytest.mark.xfail(
    strict=True,
    reason="tank volume and TSS are passthrough sensors with zero declared resolution; Euler error exceeds zero",
)
def test_dewatering_configured_error_fits_tank_sensor_resolution() -> None:
    """Configured-h tank error must fit the state sensors' declared resolution.

    Dewatering's tank volume and TSS readings are passthrough sensors with no
    noise or resolution configured. Thus the accuracy budget is zero. The
    measured order-one error constant times h is compared with that budget,
    scaled by the typical tank-state magnitude over the matched trace.
    """
    entry = next(entry for entry in SYNTHETIC_BENCHMARKS if entry.name == "dewatering")
    with jax.enable_x64(entry.requires_x64):
        original = create_environment(entry, {})
        assert isinstance(original, SYNTHETIC_ENVIRONMENT_CLASSES)
        assert isinstance(original.config, DewateringConfig)
        substeps = max(128, original.model.substeps * 16)
        starts, path_transitions, keys, action = _matched_starts(entry, substeps)
        coarse, events, status = _advance_starts(entry, original.model.integrator, original.model.substeps, starts, keys, action)
        fine, fine_events, fine_status = _advance_starts(entry, "rk4", substeps * 2, starts, keys, action)

    assert np.all(np.asarray(path_transitions) == 0)
    assert np.all(events == 0) and np.all(fine_events == 0)
    assert np.all(status == 0) and np.all(fine_status == 0)
    start_groups = _plant_groups(starts.handle._state.plant)
    tank_reference = fine["tank"]
    tank_scale = float(np.median(np.linalg.norm(tank_reference, axis=1)))
    tank_trace = np.concatenate((start_groups["tank"], tank_reference), axis=0)
    tank_norms = np.linalg.norm(tank_trace, axis=1)
    tank_range = (float(np.min(tank_norms)), float(np.max(tank_norms)))
    error = float(np.percentile(np.linalg.norm(coarse["tank"] - tank_reference, axis=1), 95))
    error_constant = error / original.config.dt_h
    relative_error = error_constant * original.config.dt_h / tank_scale
    normalized_sensor_budget = 0.0 / tank_scale
    assert relative_error <= normalized_sensor_budget, (error, tank_scale, tank_range, relative_error)
