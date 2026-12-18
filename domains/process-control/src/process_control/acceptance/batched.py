"""Gate G3: a build's transition traces under jit and scan, and lanes under vmap stay isolated.

No published source: implements ADR 008.
"""

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.boundary import STATUS_FLAGS
from process_control.acceptance.report import GateResult, Verdict

GATE = "G3 batched transition"
TOLERANCE = 1e-12
LANE_AXIS = "lanes"


def _unavailable(reason: str) -> GateResult:
    return GateResult(GATE, Verdict.UNAVAILABLE, reason, 0, 0, 0, 0, None, None)


def _lane_deviation(base: PyTree, changed: PyTree, lanes: int) -> jax.Array:
    """Largest absolute difference per lane over every leaf of two lane-batched pytrees."""
    per_leaf = [jnp.max(jnp.abs(x - y).reshape(lanes, -1), axis=1) for x, y in zip(jax.tree.leaves(base), jax.tree.leaves(changed), strict=True)]
    return jnp.max(jnp.stack(per_leaf), axis=0)


def batched_transition(
    build: Build,
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: Mapping[str, jax.Array],
    key: jax.Array,
    lanes: int,
    changed_lane: int,
    change_index: int,
    command: str,
    delta: float,
    first_affected: int,
) -> GateResult:
    """Roll identical lanes under vmap and scan, perturb one command, and check where the change lands.

    Actions carry one leading horizon axis and are copied to every lane. The lanes are vmapped under
    LANE_AXIS, so a cross-lane collective in the transition is visible to the isolation check. The
    first changed sensor must be at boundary `first_affected`, where boundary 0 is the initial state.
    """
    if lanes < 2:
        return _unavailable("lane isolation needs at least two lanes")
    if command not in actions:
        return _unavailable(f"build has no command {command!r} to change")
    transition = build.compile(params.values)
    state0 = build.initial_state(params.values, initial)
    boundary0 = build.sensors(state0)
    horizon = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, horizon)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (step.sensors, step.status)

    def rollout(
        lane_actions: Mapping[str, jax.Array],
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        return jax.lax.scan(advance, state0, (lane_actions, exogenous, keys))

    run = jax.jit(jax.vmap(rollout, axis_name=LANE_AXIS))
    base_lanes = {name: jnp.broadcast_to(value, (lanes, *value.shape)) for name, value in actions.items()}
    changed_lanes = {name: value.at[changed_lane, change_index].add(delta) if name == command else value for name, value in base_lanes.items()}
    try:
        base_final, (base_sensors, base_status) = run(base_lanes)
        changed_final, (changed_sensors, changed_status) = run(changed_lanes)
    except Exception as error:
        return GateResult(
            GATE,
            Verdict.FAIL,
            f"transition did not trace: {type(error).__name__}: {error}",
            0,
            0,
            0,
            0,
            TOLERANCE,
            None,
        )

    missing_flags = sorted(flag for flag in STATUS_FLAGS if flag not in base_status or flag not in changed_status)
    if missing_flags:
        return _unavailable(f"step status has no flags {missing_flags}")
    if not base_sensors:
        return _unavailable("step output has no sensors")
    unread = sorted(name for name in base_sensors if name not in boundary0)
    if unread:
        return _unavailable(f"build reads no initial boundary sensors {unread}")

    statuses = (base_status, changed_status)
    held = sum(int(jnp.sum(status["held"])) for status in statuses)
    invalid = sum(int(jnp.sum(~(status["sensors_valid"] & status["exogenous_valid"]))) for status in statuses)
    failed = sum(int(jnp.sum(~status["plant_valid"])) for status in statuses)
    evaluated = 2 * lanes * horizon

    others = jnp.arange(lanes) != changed_lane
    isolation = _lane_deviation((base_sensors, base_final), (changed_sensors, changed_final), lanes)
    worst_case = float(jnp.max(jnp.where(others, isolation, 0.0)))

    moved = jnp.stack([jnp.abs(base_sensors[name][changed_lane] - changed_sensors[name][changed_lane]) for name in base_sensors])
    changed_samples = jnp.any(moved > TOLERANCE, axis=0)

    if held or invalid or failed:
        verdict = Verdict.FAIL
        reason = f"{held} held, {invalid} invalid and {failed} failed intervals"
    elif not worst_case <= TOLERANCE:
        verdict = Verdict.FAIL
        reason = f"lane isolation violated: other lanes deviate by {worst_case:.3g}"
    elif not bool(jnp.any(changed_samples)):
        verdict = Verdict.FAIL
        reason = f"command change at interval {change_index} reached no sensor in lane {changed_lane}"
    else:
        first = int(jnp.argmax(changed_samples)) + 1
        if first != first_affected:
            verdict = Verdict.FAIL
            reason = f"first changed sensor at boundary {first}, expected boundary {first_affected}"
        else:
            verdict = Verdict.PASS
            reason = f"lanes isolated within {TOLERANCE:.0e}; first change at boundary {first}"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=evaluated,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=TOLERANCE,
        worst_case=worst_case,
    )
