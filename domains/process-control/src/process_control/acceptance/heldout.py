"""Gate G2: frozen-fit held-out error per sensor, and a probe that every coordinate moves a named sensor.

Worst case and threshold are ratios to each sensor's limit, so a pass needs a worst case of at most 1.

No published source: implements ADR 008.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, Coordinate, ParameterVector, PyTree
from process_control.acceptance.report import GateResult, Verdict, unavailable
from process_control.acceptance.status import interval_counts, interval_failure, missing_status_flags

GATE = "G2 held-out error"
DEFAULT_RELATIVE_STEP = 0.05
PROBE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class SensorThreshold:
    """Limits for one sensor, stated in the unit the build must declare for it."""

    unit: str
    rmse: float
    peak: float


def _stepped(coordinate: Coordinate, relative_step: float) -> float | None:
    """Value one step away that stays in range; a zero value steps across its range instead."""
    magnitude = relative_step * abs(coordinate.value)
    if magnitude == 0.0:
        magnitude = relative_step * (coordinate.high - coordinate.low)
    for candidate in (coordinate.value + magnitude, coordinate.value - magnitude):
        if coordinate.low <= candidate <= coordinate.high and candidate != coordinate.value:
            return candidate
    return None


def _trajectory(boundary: Mapping[str, jax.Array], sensors: Mapping[str, jax.Array], name: str) -> jax.Array:
    return jnp.concatenate((jnp.expand_dims(jnp.asarray(boundary[name]), 0), sensors[name]))


def _replay[ExogenousT](
    build: Build[ExogenousT],
    values: jax.Array,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    keys: jax.Array,
) -> tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], Mapping[str, jax.Array]]:
    """Boundary-0 sensors, per-interval sensors and per-interval status for one parameter vector."""
    transition = build.compile(values)
    state0 = build.initial_state(values, initial)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], ExogenousT, jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (step.sensors, step.status)

    _, (sensors, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))
    return build.sensors(state0), sensors, status


def heldout_error[ExogenousT](
    build: Build[ExogenousT],
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    rows: Mapping[str, jax.Array],
    thresholds: Mapping[str, SensorThreshold],
    key: jax.Array,
    relative_step: float = DEFAULT_RELATIVE_STEP,
    probe_tolerance: float = PROBE_TOLERANCE,
) -> GateResult:
    """Replay held-out inputs with the frozen vector, then require every coordinate to move a named sensor."""
    if not thresholds:
        return unavailable(GATE, "no sensors were named for held-out error")
    undeclared = sorted(name for name in thresholds if name not in build.sensor_units)
    if undeclared:
        return unavailable(GATE, f"build declares no unit for sensors {undeclared}")
    mismatched = sorted(name for name, limit in thresholds.items() if build.sensor_units[name] != limit.unit)
    if mismatched:
        return unavailable(GATE, f"build sensor units differ from threshold units for {mismatched}")
    missing_rows = sorted(name for name in thresholds if name not in rows)
    if missing_rows:
        return unavailable(GATE, f"no reference rows for sensors {missing_rows}")

    steps: list[tuple[str, int, float]] = []
    unperturbable: list[str] = []
    for index, coordinate in enumerate(params.coordinates):
        stepped = _stepped(coordinate, relative_step)
        if stepped is None:
            unperturbable.append(coordinate.path)
        else:
            steps.append((coordinate.path, index, stepped))
    if unperturbable:
        return unavailable(GATE, f"coordinates {unperturbable} cannot take a relative step inside their range")

    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)
    boundary0, sensors, status = _replay(build, params.values, initial, actions, exogenous, keys)
    unread = sorted(name for name in thresholds if name not in boundary0 or name not in sensors)
    if unread:
        return unavailable(GATE, f"build reads no sensors {unread}")
    missing_flags = missing_status_flags(status)
    if missing_flags:
        return unavailable(GATE, f"step status has no flags {missing_flags}")

    boundaries = intervals + 1
    row_counts = sorted({jnp.shape(rows[name])[0] for name in thresholds})
    held, invalid, failed = interval_counts(status)
    names = sorted(thresholds)
    if row_counts != [boundaries]:
        return GateResult(
            gate=GATE,
            verdict=Verdict.FAIL,
            reason=f"build returned {boundaries} boundaries but recorded rows are {row_counts}",
            evaluated=intervals,
            held=held,
            invalid=invalid,
            failed=failed,
            threshold=1.0,
            worst_case=None,
        )

    errors = {name: _trajectory(boundary0, sensors, name) - rows[name] for name in names}
    rmse = jnp.stack([jnp.sqrt(jnp.mean(errors[name] ** 2)) for name in names])
    peak = jnp.stack([jnp.max(jnp.abs(errors[name])) for name in names])
    rmse_limit = jnp.asarray([thresholds[name].rmse for name in names])
    peak_limit = jnp.asarray([thresholds[name].peak for name in names])
    ratios = jnp.maximum(rmse / rmse_limit, peak / peak_limit)
    worst = int(jnp.argmax(ratios))
    worst_case = float(ratios[worst])

    integrity = interval_failure(held, invalid, failed)
    if integrity is not None:
        verdict = Verdict.FAIL
        reason = integrity
    elif not worst_case <= 1.0:
        verdict = Verdict.FAIL
        reason = (
            f"{names[worst]} rmse {float(rmse[worst]):.3g} (limit {float(rmse_limit[worst]):.3g}), "
            f"peak {float(peak[worst]):.3g} (limit {float(peak_limit[worst]):.3g}) exceeds its threshold"
        )
    else:
        movement = {}
        for path, index, stepped in steps:
            values = params.values.at[index].set(stepped)
            perturbed_boundary0, perturbed_sensors, _ = _replay(build, values, initial, actions, exogenous, keys)
            movement[path] = max(
                float(jnp.max(jnp.abs(_trajectory(perturbed_boundary0, perturbed_sensors, name) - _trajectory(boundary0, sensors, name))))
                for name in names
            )
        weakest = min(movement, key=lambda path: movement[path])
        inert = sorted(path for path, moved in movement.items() if moved <= probe_tolerance)
        if inert:
            verdict = Verdict.FAIL
            reason = (
                f"coordinates {inert} moved no named sensor by more than {probe_tolerance:.0e}; "
                f"weakest {weakest} moved {movement[weakest]:.3g}"
            )
        else:
            verdict = Verdict.PASS
            reason = (
                f"all {boundaries} boundaries within limits; worst {names[worst]} at {worst_case:.2f} of its limit; "
                f"every coordinate moves a named sensor (weakest {weakest} by {movement[weakest]:.3g})"
            )

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=intervals,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=1.0,
        worst_case=worst_case,
    )
