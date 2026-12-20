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
from process_control.unit_registry import convert_unit

GATE = "G2 held-out error"
DEFAULT_RELATIVE_STEP = 0.05
PROBE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class SensorThreshold:
    """Limits and oracle unit for one sensor."""

    unit: str
    rmse: float
    peak: float


@dataclass(frozen=True, slots=True)
class StateThreshold:
    """Error limits and oracle unit for one dotted state path."""

    unit: str
    rmse: float
    peak: float


def _converted_limit(value: float, source: str, target: str) -> jax.Array:
    """Convert an error magnitude without applying affine unit offsets."""
    return convert_unit(value, source, target) - convert_unit(0.0, source, target)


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


def _state_leaf(state: PyTree, path: tuple[str, ...]) -> jax.Array:
    """Resolve a state path using BoundModelBuild's dotted dict, attribute and sequence convention."""
    for tree_path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
        parts: list[str] = []
        for key in tree_path:
            if isinstance(key, jax.tree_util.DictKey):
                parts.append(str(key.key))
            elif isinstance(key, jax.tree_util.GetAttrKey):
                parts.append(key.name)
            elif isinstance(key, jax.tree_util.SequenceKey):
                parts.append(str(key.idx))
            else:
                raise ValueError(f"unsupported state path component {key!r}")
        if tuple(parts) == path:
            return jnp.asarray(leaf)
    raise KeyError(".".join(path))


def _state_trajectory(state0: PyTree, states: PyTree, path: tuple[str, ...]) -> jax.Array:
    """Return one named state value at boundary 0 and after each interval."""
    return jnp.concatenate((jnp.expand_dims(_state_leaf(state0, path), 0), _state_leaf(states, path)))


def _replay[ExogenousT](
    build: Build[ExogenousT],
    values: jax.Array,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    keys: jax.Array,
) -> tuple[PyTree, PyTree, Mapping[str, jax.Array], Mapping[str, jax.Array], Mapping[str, jax.Array]]:
    """Initial state, state trajectory, boundary-0 sensors, interval sensors and status."""
    transition = build.compile(values)
    state0 = build.initial_state(values, initial)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], ExogenousT, jax.Array]
    ) -> tuple[PyTree, tuple[PyTree, Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (step.state, step.sensors, step.status)

    _, (states, sensors, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))
    return state0, states, build.sensors(state0), sensors, status


def heldout_error[ExogenousT](
    build: Build[ExogenousT],
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    rows: Mapping[str, jax.Array],
    thresholds: Mapping[str, SensorThreshold],
    state_rows: Mapping[tuple[str, ...], jax.Array] | None = None,
    state_thresholds: Mapping[tuple[str, ...], StateThreshold] | None = None,
    state_units: Mapping[tuple[str, ...], str] | None = None,
    key: jax.Array,
    relative_step: float = DEFAULT_RELATIVE_STEP,
    probe_tolerance: float = PROBE_TOLERANCE,
) -> GateResult:
    """Replay held-out inputs with the frozen vector, then require every coordinate to move a named target."""
    state_rows = {} if state_rows is None else state_rows
    state_thresholds = {} if state_thresholds is None else state_thresholds
    state_units = {} if state_units is None else state_units
    if not thresholds and not state_thresholds:
        return unavailable(GATE, "no sensors or state paths were named for held-out error")
    undeclared = sorted(name for name in thresholds if name not in build.sensor_units)
    if undeclared:
        return unavailable(GATE, f"build declares no unit for sensors {undeclared}")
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

    if set(state_thresholds) - set(state_rows):
        missing = sorted(set(state_thresholds) - set(state_rows))
        return unavailable(GATE, f"no reference rows for state paths {missing}")
    if set(state_thresholds) - set(state_units):
        missing = sorted(set(state_thresholds) - set(state_units))
        return unavailable(GATE, f"no native unit for state paths {missing}")

    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)
    state0, states, boundary0, sensors, status = _replay(build, params.values, initial, actions, exogenous, keys)
    unread = sorted(name for name in thresholds if name not in boundary0 or name not in sensors)
    if unread:
        return unavailable(GATE, f"build reads no sensors {unread}")
    missing_flags = missing_status_flags(status)
    if missing_flags:
        return unavailable(GATE, f"step status has no flags {missing_flags}")

    boundaries = intervals + 1
    row_counts = sorted(
        {jnp.shape(rows[name])[0] for name in thresholds}
        | {jnp.shape(state_rows[path])[0] for path in state_thresholds}
    )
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

    targets: dict[str, tuple[jax.Array, jax.Array, jax.Array, jax.Array]] = {
        f"sensor {name}": (
            _trajectory(boundary0, sensors, name),
            convert_unit(rows[name], thresholds[name].unit, build.sensor_units[name]),
            _converted_limit(thresholds[name].rmse, thresholds[name].unit, build.sensor_units[name]),
            _converted_limit(thresholds[name].peak, thresholds[name].unit, build.sensor_units[name]),
        )
        for name in names
    }
    for path, limit in state_thresholds.items():
        label = ".".join(path)
        try:
            actual = _state_trajectory(state0, states, path)
        except KeyError:
            return unavailable(GATE, f"build state has no path {label!r}")
        targets[f"state {label}"] = (
            actual,
            convert_unit(state_rows[path], limit.unit, state_units[path]),
            _converted_limit(limit.rmse, limit.unit, state_units[path]),
            _converted_limit(limit.peak, limit.unit, state_units[path]),
        )
    target_names = sorted(targets)
    errors = {name: targets[name][0] - targets[name][1] for name in target_names}
    rmse = jnp.stack([jnp.sqrt(jnp.mean(errors[name] ** 2)) for name in target_names])
    peak = jnp.stack([jnp.max(jnp.abs(errors[name])) for name in target_names])
    rmse_limit = jnp.stack([jnp.asarray(targets[name][2]) for name in target_names])
    peak_limit = jnp.stack([jnp.asarray(targets[name][3]) for name in target_names])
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
            f"{target_names[worst]} rmse {float(rmse[worst]):.3g} (limit {float(rmse_limit[worst]):.3g}), "
                f"peak {float(peak[worst]):.3g} (limit {float(peak_limit[worst]):.3g}) exceeds its threshold"
        )
    else:
        movement = {}
        for path, index, stepped in steps:
            values = params.values.at[index].set(stepped)
            perturbed_state0, perturbed_states, perturbed_boundary0, perturbed_sensors, _ = _replay(
                build, values, initial, actions, exogenous, keys
            )
            movement_targets = {
                f"sensor {name}": _trajectory(perturbed_boundary0, perturbed_sensors, name) for name in names
            }
            for state_path in state_thresholds:
                label = ".".join(state_path)
                try:
                    movement_targets[f"state {label}"] = _state_trajectory(perturbed_state0, perturbed_states, state_path)
                except KeyError:
                    return unavailable(GATE, f"build state has no path {label!r}")
            movement[path] = max(
                float(jnp.max(jnp.abs(movement_targets[name] - targets[name][0]))) for name in target_names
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
                f"all {boundaries} boundaries within limits; worst {target_names[worst]} at {worst_case:.2f} of its limit; "
                f"every coordinate moves a named target (weakest {weakest} by {movement[weakest]:.3g})"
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
