"""Gate G5: spill booked across a mid-interval capacity crossing, checked against an oracle.

No published source: implements ADR 008.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.report import GateResult, Verdict, unavailable
from process_control.acceptance.status import interval_counts, interval_failure, missing_status_flags

GATE = "G5 mid-interval spill"


def spill_across_crossing[ExogenousT](
    build: Build[ExogenousT],
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    key: jax.Array,
    inventory: str,
    transfer_keys: Sequence[str],
    spill_key: str,
    interval_range: tuple[int, int],
    threshold: float,
    expected_spills: Sequence[float] | None = None,
    expected_total_spill: float | None = None,
) -> GateResult:
    """Run a crossing schedule and check interval or cumulative spill against its oracle.

    The spill is reported as a signed positive-in transfer, so the booked volume is its negation.
    transfer_keys are the transfers that close the inventory and must include spill_key. The schedule
    contains exactly the intervals in the stated half-open interval_range.
    """
    start_index, stop_index = interval_range
    if start_index < 0 or stop_index <= start_index:
        raise ValueError("G5 interval range must be a non-empty half-open range")
    if (expected_spills is None) == (expected_total_spill is None):
        raise ValueError("G5 requires exactly one per-interval or cumulative spill oracle")
    if expected_spills is not None and len(expected_spills) != stop_index - start_index:
        raise ValueError("G5 per-interval oracle length must match the interval range")
    if spill_key not in transfer_keys:
        raise ValueError("G5 transfer keys must include the spill key")
    if threshold <= 0:
        raise ValueError("G5 threshold must be positive")

    action_leaves = jax.tree.leaves(actions)
    if not action_leaves:
        return unavailable(GATE, "no action schedule was provided")
    intervals = action_leaves[0].shape[0]
    if intervals != stop_index - start_index:
        return unavailable(GATE, f"action schedule has {intervals} intervals for range {interval_range}")

    state0 = build.initial_state(params.values, initial)
    start = build.inventories(state0)
    if inventory not in start:
        return unavailable(GATE, f"build reports no inventory {inventory!r}")
    transition = build.compile(params.values)
    keys = jax.random.split(key, intervals)

    def at_actions(index: int) -> dict[str, jax.Array]:
        return {name: values[index] for name, values in actions.items()}

    def at_exogenous(index: int) -> ExogenousT:
        def select(value: jax.Array) -> jax.Array:
            return value[index]

        return jax.tree.map(select, exogenous)

    def at_key(index: int) -> jax.Array:
        return keys[index]

    first = transition(state0, at_actions(0), at_exogenous(0), at_key(0))
    missing_keys = sorted(name for name in (*transfer_keys, spill_key) if name not in first.transfers)
    if missing_keys:
        return unavailable(GATE, f"step reports no transfers {missing_keys}")
    missing_flags = missing_status_flags(first.status)
    if missing_flags:
        return unavailable(GATE, f"step status has no flags {missing_flags}")

    def advance(
        state: PyTree,
        inputs: tuple[Mapping[str, jax.Array], ExogenousT, jax.Array],
    ) -> tuple[PyTree, tuple[jax.Array, jax.Array, Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        end = build.inventories(step.state)
        transferred = sum(step.transfers[name] for name in transfer_keys)
        closure = end[inventory] - build.inventories(state)[inventory] - transferred
        return step.state, (-step.transfers[spill_key], closure, step.status)

    _, (spills, closures, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))
    held, invalid, failed = interval_counts(status)
    actual_total = float(jnp.sum(spills))
    if expected_spills is None:
        if expected_total_spill is None:
            raise ValueError("G5 cumulative oracle has no expected total")
        oracle_error = abs(actual_total - expected_total_spill)
        oracle_reason = f"total spill {actual_total:.6g} vs oracle {expected_total_spill:.6g}"
    else:
        errors = jnp.abs(spills - jnp.asarray(expected_spills))
        oracle_error = float(jnp.max(errors))
        worst_interval = start_index + int(jnp.argmax(errors))
        oracle_reason = f"interval {worst_interval} spill {float(spills[worst_interval - start_index]):.6g} " \
            f"vs oracle {expected_spills[worst_interval - start_index]:.6g}"
    closure_error = float(jnp.max(jnp.abs(closures)))
    worst_case = max(oracle_error, closure_error)

    integrity = interval_failure(held, invalid, failed)
    if integrity is not None:
        verdict = Verdict.FAIL
        reason = integrity
    elif not worst_case <= threshold:
        verdict = Verdict.FAIL
        reason = f"{oracle_reason} (error {oracle_error:.3g}); closure residual {closure_error:.3g}; threshold {threshold:.3g}"
    else:
        verdict = Verdict.PASS
        reason = f"{oracle_reason} and closes within {threshold:.3g} over intervals [{start_index}, {stop_index})"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=intervals,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=threshold,
        worst_case=worst_case,
    )
