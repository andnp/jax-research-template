"""Gate G6: changing only sensor lag or delay coordinates leaves every physical quantity unchanged.

No published source: implements ADR 008.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.boundary import STATUS_FLAGS
from process_control.acceptance.report import GateResult, Verdict

GATE = "G6 sensor-delay isolation"
TOLERANCE = 1e-5


def _unavailable(reason: str) -> GateResult:
    return GateResult(GATE, Verdict.UNAVAILABLE, reason, 0, 0, 0, 0, None, None)


def _layout(params: ParameterVector) -> tuple[tuple[str, str, float, float, str], ...]:
    return tuple((c.path, c.unit, c.low, c.high, c.source) for c in params.coordinates)


def _rollout(
    build: Build,
    values: jax.Array,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: Mapping[str, jax.Array],
    keys: jax.Array,
) -> tuple[Mapping[str, jax.Array], ...]:
    """Return inventories and sensors at boundaries 0..N, then transfers and status per interval."""
    transition = build.compile(values)
    state0 = build.initial_state(values, initial)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], ...]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (build.inventories(step.state), step.sensors, step.transfers, step.status)

    _, (inventories, sensors, transfers, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))
    start_inventories = build.inventories(state0)
    start_sensors = build.sensors(state0)
    boundary_inventories = {
        name: jnp.concatenate((jnp.expand_dims(start_inventories[name], 0), inventories[name]))
        for name in start_inventories
    }
    boundary_sensors = {
        name: jnp.concatenate((jnp.expand_dims(start_sensors[name], 0), sensors[name]))
        for name in start_sensors
        if name in sensors
    }
    return boundary_inventories, boundary_sensors, transfers, status


def delay_isolation(
    build: Build,
    params: ParameterVector,
    *,
    delayed: ParameterVector,
    sensor_paths: Sequence[str],
    measurement_sensors: Sequence[str],
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: Mapping[str, jax.Array],
    key: jax.Array,
    tolerance: float = TOLERANCE,
) -> GateResult:
    """Run both vectors open loop under lax.scan and compare inventories and transfers, not sensors.

    The delayed vector may differ from params only in sensor_paths. measurement_sensors are the declared
    sensors that must move; no sensor is compared for equality because every sensor is a measurement.
    """
    if not sensor_paths:
        return _unavailable("no sensor-dynamics coordinates were named")
    if not measurement_sensors:
        return _unavailable("no measurement sensors were named")
    if _layout(params) != _layout(delayed):
        return _unavailable("the two parameter vectors declare different coordinates")
    paths = [coordinate.path for coordinate in params.coordinates]
    undeclared = sorted(set(sensor_paths) - set(paths))
    if undeclared:
        return _unavailable(f"sensor-dynamics coordinates {undeclared} are not declared")
    unknown_sensors = sorted(set(measurement_sensors) - set(build.sensor_units))
    if unknown_sensors:
        return _unavailable(f"build declares no sensors {unknown_sensors}")
    base_values = np.asarray(params.values, dtype=np.float64)
    other_values = np.asarray(delayed.values, dtype=np.float64)
    physics_changed = sorted(
        path for path, a, b in zip(paths, base_values, other_values, strict=True) if a != b and path not in sensor_paths
    )
    if physics_changed:
        return _unavailable(f"coordinates {physics_changed} differ but are not sensor-dynamics coordinates")

    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)
    base_inv, base_sensors, base_transfers, base_status = _rollout(
        build, params.values, initial, actions, exogenous, keys
    )
    other_inv, other_sensors, other_transfers, other_status = _rollout(
        build, delayed.values, initial, actions, exogenous, keys
    )
    missing_flags = sorted(flag for flag in STATUS_FLAGS if flag not in base_status or flag not in other_status)
    if missing_flags:
        return _unavailable(f"step status has no flags {missing_flags}")
    missing_transfers = sorted(name for name in build.transfer_units if name not in base_transfers)
    if missing_transfers:
        return _unavailable(f"step reports no transfers {missing_transfers}")
    unread = sorted(name for name in measurement_sensors if name not in base_sensors)
    if unread:
        return _unavailable(f"step output has no sensors {unread}")
    if not base_inv:
        return _unavailable("build declares no inventories to compare")

    statuses = (base_status, other_status)
    held = sum(int(jnp.sum(status["held"])) for status in statuses)
    invalid = sum(int(jnp.sum(~(status["sensors_valid"] & status["exogenous_valid"]))) for status in statuses)
    failed = sum(int(jnp.sum(~status["plant_valid"])) for status in statuses)

    deviations: dict[str, jax.Array] = {}
    for name in base_inv:
        deviations[f"inventory {name}"] = jnp.max(jnp.abs(base_inv[name] - other_inv[name]))
    for name in base_transfers:
        deviations[f"transfer {name}"] = jnp.max(jnp.abs(base_transfers[name] - other_transfers[name]))
    values = {label: float(value) for label, value in deviations.items()}
    worst_case = float(jnp.max(jnp.stack(list(deviations.values()))))
    sensor_moves = {
        name: float(jnp.max(jnp.abs(base_sensors[name] - other_sensors[name]))) for name in measurement_sensors
    }

    moved_physics = [(label, value) for label, value in values.items() if not value <= tolerance]
    moved_sensors = [name for name, value in sensor_moves.items() if not value <= tolerance]
    if held or invalid or failed:
        verdict = Verdict.FAIL
        reason = f"{held} held, {invalid} invalid and {failed} failed intervals"
    elif moved_physics:
        label, value = moved_physics[0]
        verdict = Verdict.FAIL
        reason = f"{label} moved by {value:.3g} when only {sorted(sensor_paths)} changed"
    elif not moved_sensors:
        verdict = Verdict.FAIL
        reason = f"{sorted(sensor_paths)} changed no measurement sensor in {sorted(measurement_sensors)}"
    else:
        verdict = Verdict.PASS
        reason = (
            f"{len(values)} physical quantities agree within {tolerance:.0e}; "
            f"sensors {sorted(moved_sensors)} moved"
        )

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=2 * intervals,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=tolerance,
        worst_case=worst_case,
    )
