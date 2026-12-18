"""Gate G4: inventory closure per scope and basis over a scanned trajectory.

No published source: implements ADR 008.
"""

import math
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp

from process_control.acceptance.adapter import Build, ParameterVector, PyTree
from process_control.acceptance.boundary import STATUS_FLAGS
from process_control.acceptance.report import GateResult, Verdict
from process_control.conservation.balance import check_conservation

GATE = "G4 inventory closure"


def _unavailable(reason: str) -> GateResult:
    return GateResult(GATE, Verdict.UNAVAILABLE, reason, 0, 0, 0, 0, None, None)


def _basis(scope: str) -> str:
    return scope.rsplit(".", 1)[-1]


def inventory_closure(
    build: Build,
    params: ParameterVector,
    *,
    initial: Mapping[str, jax.Array],
    actions: Mapping[str, jax.Array],
    exogenous: Mapping[str, jax.Array],
    key: jax.Array,
    scopes: Mapping[str, Sequence[str]],
    thresholds: Mapping[str, float],
) -> GateResult:
    """Run N intervals under lax.scan and close each scope's inventory against its signed transfers.

    scopes maps an inventory key to the transfer keys that belong to it; declared sources are reported
    as positive-in transfers. thresholds are keyed by basis, the suffix after the last dot of a scope.
    The reported threshold and worst case belong to the worst scope: the one whose largest residual is
    furthest above its own threshold.
    """
    if not scopes or any(not names for names in scopes.values()):
        return _unavailable("every inventory scope needs at least one transfer key")
    unthresholded = sorted(scope for scope in scopes if _basis(scope) not in thresholds)
    if unthresholded:
        return _unavailable(f"no threshold for the bases of scopes {unthresholded}")
    if not all(thresholds[_basis(scope)] > 0.0 for scope in scopes):
        raise ValueError("closure thresholds must be positive")
    transition = build.compile(params.values)
    state0 = build.initial_state(params.values, initial)
    start = build.inventories(state0)
    missing_scopes = sorted(scope for scope in scopes if scope not in start)
    if missing_scopes:
        return _unavailable(f"build reports no inventory for scopes {missing_scopes}")
    intervals = jax.tree.leaves(actions)[0].shape[0]
    keys = jax.random.split(key, intervals)

    def advance(
        state: PyTree, inputs: tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array]
    ) -> tuple[PyTree, tuple[Mapping[str, jax.Array], Mapping[str, jax.Array], Mapping[str, jax.Array]]]:
        action, exogenous_step, step_key = inputs
        step = transition(state, action, exogenous_step, step_key)
        return step.state, (build.inventories(step.state), step.transfers, step.status)

    _, (inventories, transfers, status) = jax.lax.scan(advance, state0, (actions, exogenous, keys))

    wanted = sorted({name for names in scopes.values() for name in names})
    missing_transfers = [name for name in wanted if name not in transfers]
    if missing_transfers:
        return _unavailable(f"step reports no transfers {missing_transfers}")
    missing_flags = sorted(flag for flag in STATUS_FLAGS if flag not in status)
    if missing_flags:
        return _unavailable(f"step status has no flags {missing_flags}")

    held = int(jnp.sum(status["held"]))
    invalid = int(jnp.sum(~(status["sensors_valid"] & status["exogenous_valid"])))
    failed = int(jnp.sum(~status["plant_valid"]))
    valid = ~status["held"] & status["sensors_valid"] & status["exogenous_valid"] & status["plant_valid"]

    checks = {}
    for scope, names in scopes.items():
        boundaries = jnp.concatenate((jnp.expand_dims(jnp.asarray(start[scope]), 0), inventories[scope]))
        checks[scope] = check_conservation(
            boundaries,
            {name: transfers[name] for name in names},
            valid=valid,
            atol=thresholds[_basis(scope)],
        )

    worst_scope = max(
        scopes, key=lambda scope: float(checks[scope].worst_abs_residual) / thresholds[_basis(scope)]
    )
    worst = checks[worst_scope]
    worst_case = float(worst.worst_abs_residual)
    worst_interval = int(worst.worst_index)
    threshold = thresholds[_basis(worst_scope)]
    evaluated = intervals * len(scopes)

    if held or invalid or failed:
        verdict = Verdict.FAIL
        reason = f"{held} held, {invalid} invalid and {failed} failed intervals"
    elif not all(bool(jnp.all(check.passed)) for check in checks.values()):
        verdict = Verdict.FAIL
        residual = "non-finite residual" if not math.isfinite(worst_case) else f"residual {worst_case:.3g}"
        reason = f"worst scope {worst_scope} at interval {worst_interval}: {residual} exceeds {threshold:.3g}"
    else:
        verdict = Verdict.PASS
        reason = (
            f"{len(scopes)} scopes close over {intervals} intervals; "
            f"worst {worst_case:.3g} in {worst_scope} at interval {worst_interval}"
        )

    return GateResult(
        gate=GATE,
        verdict=verdict,
        reason=reason,
        evaluated=evaluated,
        held=held,
        invalid=invalid,
        failed=failed,
        threshold=threshold,
        worst_case=worst_case,
    )
