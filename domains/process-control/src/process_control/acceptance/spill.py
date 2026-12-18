"""Gate G5: spill booked across a mid-interval capacity crossing, checked against an oracle.

No published source: implements ADR 008.
"""

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, ParameterVector
from process_control.acceptance.report import GateResult, Verdict, unavailable
from process_control.acceptance.status import interval_counts, interval_failure, missing_status_flags

GATE = "G5 mid-interval spill"


def spill_across_crossing[ExogenousT](
    build: Build[ExogenousT],
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    action: Mapping[str, jax.Array],
    exogenous: ExogenousT,
    key: jax.Array,
    inventory: str,
    transfer_keys: Sequence[str],
    spill_key: str,
    expected_spill: float,
    threshold: float,
) -> GateResult:
    """Run one interval and check the spill transfer and inventory closure against the oracle.

    The spill is reported as a signed positive-in transfer, so the booked volume is its negation.
    transfer_keys are the transfers that close the inventory and must include spill_key.
    """
    state0 = build.initial_state(params.values, initial)
    start = build.inventories(state0)
    if inventory not in start:
        return unavailable(GATE, f"build reports no inventory {inventory!r}")
    step = build.compile(params.values)(state0, action, exogenous, key)
    missing_keys = sorted(name for name in (*transfer_keys, spill_key) if name not in step.transfers)
    if missing_keys:
        return unavailable(GATE, f"step reports no transfers {missing_keys}")
    missing_flags = missing_status_flags(step.status)
    if missing_flags:
        return unavailable(GATE, f"step status has no flags {missing_flags}")

    end = build.inventories(step.state)
    held, invalid, failed = interval_counts(step.status)

    spill = -float(step.transfers[spill_key])
    transferred = sum(step.transfers[name] for name in transfer_keys)
    closure = float(end[inventory] - start[inventory] - transferred)
    spill_error = abs(spill - expected_spill)
    worst_case = float(jnp.max(jnp.abs(jnp.asarray([spill_error, closure]))))

    integrity = interval_failure(held, invalid, failed)
    if integrity is not None:
        verdict = Verdict.FAIL
        reason = integrity
    elif not worst_case <= threshold:
        verdict = Verdict.FAIL
        reason = (
            f"spill {spill:.6g} vs oracle {expected_spill:.6g} (error {spill_error:.3g}); "
            f"closure residual {closure:.3g}; threshold {threshold:.3g}"
        )
    else:
        verdict = Verdict.PASS
        reason = f"spill {spill:.6g} matches oracle {expected_spill:.6g} and closes within {threshold:.3g}"

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=1,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=threshold,
        worst_case=worst_case,
    )
