"""Gate G8: a build's own interval flags must agree with independent evidence from raw readings.

No published source: implements ADR 008.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.report import GateResult, Verdict, unavailable
from process_control.acceptance.status import interval_counts, missing_status_flags

GATE = "G8 interval accounting"
FLAG_ORDER = ("exogenous_valid", "sensors_valid", "plant_valid", "held")


def _nonfinite_rows(tree: PyTree, intervals: int) -> jax.Array:
    bad = jnp.zeros(intervals, dtype=bool)
    for leaf in jax.tree.leaves(tree):
        flat = jnp.reshape(jnp.asarray(leaf), (intervals, -1))
        bad = bad | jnp.any(~jnp.isfinite(flat), axis=1)
    return bad


def _all_finite(tree: PyTree) -> jax.Array:
    finite = jnp.array(True)
    for leaf in jax.tree.leaves(tree):
        finite = finite & jnp.all(jnp.isfinite(leaf))
    return finite


def _bit_pattern(values: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(values, jnp.dtype(f"uint{8 * values.dtype.itemsize}"))


def _repeated_rows(boundaries: jax.Array) -> jax.Array:
    same = _bit_pattern(boundaries[1:]) == _bit_pattern(boundaries[:-1])
    return jnp.all(jnp.reshape(same, (same.shape[0], -1)), axis=1)


def interval_accounting[ExogenousT](
    build: Build[ExogenousT],
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    key: jax.Array,
    always_changing: Sequence[str],
    motion_tolerances: Mapping[str, float],
    plateau_intervals: Mapping[str, Sequence[tuple[int, int]]],
) -> GateResult:
    """Run N intervals under lax.scan and audit each interval's status flags against the raw readings.

    always_changing names the sensors that must move at least their tolerance on each interval, except
    in the declared half-open plateau ranges. A bitwise repeat of all of them at a boundary is a held
    interval. Flags disagree when exogenous_valid is not the finiteness of the
    exogenous inputs, sensors_valid is not the finiteness of the sensors, plant_valid is not the
    finiteness of the sensors and state, or held is not a bitwise repeat of the always-changing sensors.
    """
    if not always_changing:
        return unavailable(GATE, "no always-changing sensors were named")
    if set(motion_tolerances) != set(always_changing):
        return unavailable(GATE, "motion tolerances must name every always-changing sensor exactly once")
    if set(plateau_intervals) - set(always_changing):
        return unavailable(GATE, "plateau intervals name sensors that are not always-changing")
    undeclared = sorted(name for name in always_changing if name not in build.sensor_units)
    if undeclared:
        return unavailable(GATE, f"build declares no sensors {undeclared}")
    transition = build.compile(params.values)
    state0 = build.initial_state(params.values, initial)
    boundary0 = build.sensors(state0)
    unread = sorted(name for name in always_changing if name not in boundary0)
    if unread:
        return unavailable(GATE, f"build reads no initial boundary sensors {unread}")
    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], ExogenousT, jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (step.sensors, step.status, _all_finite(step.state))

    _, (sensors, status, state_finite) = jax.lax.scan(advance, state0, (actions, exogenous, keys))

    absent = sorted(name for name in always_changing if name not in sensors)
    if absent:
        return unavailable(GATE, f"step output has no sensors {absent}")
    missing_flags = missing_status_flags(status)
    if missing_flags:
        return unavailable(GATE, f"step status has no flags {missing_flags}")

    boundaries = {
        name: jnp.concatenate((jnp.expand_dims(jnp.asarray(boundary0[name]), 0), sensors[name]))
        for name in always_changing
    }
    plateaus: dict[str, jax.Array] = {}
    for name in always_changing:
        allowed = jnp.zeros(intervals, dtype=bool)
        for start, end in plateau_intervals.get(name, ()):
            if end > intervals:
                return unavailable(GATE, f"plateau interval [{start}, {end}) exceeds {intervals} intervals")
            allowed = allowed.at[start:end].set(True)
        plateaus[name] = allowed
    motion_mismatch = {
        name: jnp.any(jnp.abs(boundaries[name][1:] - boundaries[name][:-1]) < tolerance, axis=tuple(range(1, boundaries[name].ndim)))
        if boundaries[name].ndim > 1
        else jnp.abs(boundaries[name][1:] - boundaries[name][:-1]) < tolerance
        for name, tolerance in motion_tolerances.items()
    }
    too_still = jnp.stack([motion_mismatch[name] & ~plateaus[name] for name in always_changing])
    motion_bad = jnp.any(too_still, axis=0)
    repeated = jnp.all(
        jnp.stack([_repeated_rows(boundaries[name]) for name in always_changing]), axis=0
    )
    all_plateau = jnp.all(jnp.stack([plateaus[name] for name in always_changing]), axis=0)
    exogenous_bad = _nonfinite_rows(exogenous, intervals)
    sensor_bad = _nonfinite_rows(sensors, intervals)
    state_bad = ~state_finite
    motion_bad = motion_bad & ~(exogenous_bad | sensor_bad | state_bad)

    expected = {
        "exogenous_valid": ~exogenous_bad,
        "sensors_valid": ~sensor_bad,
        "plant_valid": ~(state_bad | sensor_bad),
        "held": repeated & ~all_plateau,
    }
    mismatch = jnp.stack([jnp.asarray(status[flag]) != expected[flag] for flag in FLAG_ORDER])
    mismatch_np = np.asarray(mismatch)

    recomputed = (
        int(jnp.sum(repeated & ~all_plateau)),
        int(jnp.sum(exogenous_bad | sensor_bad)),
        int(jnp.sum(state_bad | sensor_bad)),
    )
    reported = interval_counts(status)

    if mismatch_np.any():
        first_interval = int(np.argmax(mismatch_np.any(axis=0)))
        first_flag = FLAG_ORDER[int(np.argmax(mismatch_np[:, first_interval]))]
        verdict = Verdict.FAIL
        reason = f"interval {first_interval} disagrees on {first_flag}"
    elif bool(jnp.any(motion_bad)):
        first_interval = int(jnp.argmax(motion_bad))
        sensors_below = [name for name in always_changing if bool(motion_mismatch[name][first_interval])]
        verdict = Verdict.FAIL
        reason = f"interval {first_interval} moved less than tolerance for sensors {sensors_below} outside declared plateaus"
    else:
        verdict = Verdict.PASS
        reason = (
            f"all {intervals} intervals agree with the readings; "
            f"reported and recomputed held/invalid/failed are {reported} and {recomputed}"
        )

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=intervals,
        held=recomputed[0],
        invalid=recomputed[1],
        failed=recomputed[2],
        threshold=None,
        worst_case=None,
    )
