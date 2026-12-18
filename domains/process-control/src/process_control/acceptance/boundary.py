"""Gate G1: N+1 boundary alignment of a build's sensor trajectory against recorded rows."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.report import GateResult, Verdict

GATE = "G1 boundary alignment"
STATUS_FLAGS = ("held", "sensors_valid", "exogenous_valid", "plant_valid")


def _unavailable(reason: str) -> GateResult:
    return GateResult(GATE, Verdict.UNAVAILABLE, reason, 0, 0, 0, 0, None, None)


def boundary_alignment(
    build: Build,
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    initial_sensors: Mapping[str, jax.Array] | None,
    actions: Mapping[str, jax.Array],
    exogenous: Mapping[str, jax.Array],
    rows: Mapping[str, jax.Array],
    key: jax.Array,
    tolerance: float = 1e-9,
) -> GateResult:
    """Run N intervals under lax.scan and compare boundaries 0..N with recorded rows 0..N."""
    if not rows:
        return _unavailable("no recorded rows were provided")
    undeclared = sorted(name for name in rows if name not in build.sensor_units)
    if undeclared:
        return _unavailable(f"build declares no unit for sensors {undeclared}")
    if initial_sensors is None:
        return _unavailable("initial boundary sensor readings were not provided")
    unread = sorted(name for name in rows if name not in initial_sensors)
    if unread:
        return _unavailable(f"initial boundary has no reading for sensors {unread}")

    transition = build.compile(params.values)
    state0 = build.initial_state(params.values, initial)
    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (step.sensors, step.status)

    _, (sensors, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))

    absent = sorted(name for name in rows if name not in sensors)
    if absent:
        return _unavailable(f"step output has no sensors {absent}")
    missing_flags = sorted(flag for flag in STATUS_FLAGS if flag not in status)
    if missing_flags:
        return _unavailable(f"step status has no flags {missing_flags}")

    boundaries = intervals + 1
    row_counts = sorted({jnp.shape(rows[name])[0] for name in rows})
    held = int(jnp.sum(status["held"]))
    invalid = int(jnp.sum(~(status["sensors_valid"] & status["exogenous_valid"])))
    failed = int(jnp.sum(~status["plant_valid"]))

    if row_counts != [boundaries]:
        worst_case = None
        verdict = Verdict.FAIL
        reason = f"build returned {boundaries} boundaries but recorded rows are {row_counts}"
    else:
        predicted = {
            name: jnp.concatenate(
                (jnp.expand_dims(jnp.asarray(initial_sensors[name]), 0), sensors[name])
            )
            for name in rows
        }
        worst_case = float(
            jnp.max(jnp.stack([jnp.max(jnp.abs(predicted[name] - rows[name])) for name in rows]))
        )
        if held or invalid or failed:
            verdict = Verdict.FAIL
            reason = f"{held} held, {invalid} invalid and {failed} failed intervals"
        elif not worst_case <= tolerance:
            verdict = Verdict.FAIL
            reason = f"worst boundary error {worst_case:.3g} exceeds {tolerance:.3g}"
        else:
            verdict = Verdict.PASS
            reason = f"all {boundaries} boundaries align within {tolerance:.3g}"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=boundaries,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=tolerance,
        worst_case=worst_case,
    )
