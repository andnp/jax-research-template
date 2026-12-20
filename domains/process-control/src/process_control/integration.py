"""Guarded explicit-Euler, RK4 and ETDRK4 trials inside a bounded, transactional advance.

Every continuous model advances through `advance`. A trial runs its method's guarded stage evaluations of
the whole system with modes frozen; the driver alone decides acceptance, halves rejected durations, locates
mode-changing events, commits stage quadratures only with the accepted segment, and applies the
projection once per nominal substep. Work is bounded so the advance stages under `jit` and batches under
`vmap`. Reverse-mode differentiation follows the fixed retry and event path.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from process_control._jax_dataclass import jax_dataclass
from process_control.event_location import Bracket, LocatorStatus, Trial, locate_crossing, run_zero_time_chain, select_earliest
from process_control.event_registry import EventRegistry
from process_control.events import CrossingDirection
from process_control.integration_records import NO_REASON, AdvanceChecks, AdvanceResult, AdvanceStatus, CheckResult, IntegrationContext
from process_control.ledger import commit_if_accepted, rk4_weighted_rate, segment_integral

PROJECTION = "projection"
NONFINITE_STATE = "finite_state"


@jax_dataclass
class StateCheck:
    """Whether a state fails a hard domain check or only a continuation check, and the first failing reason id."""

    hard: jax.Array
    continuation: jax.Array
    reason: jax.Array


@jax_dataclass
class StageResult[S]:
    """One guarded stage: the derivative, its ledger rates, and the pre- and post-evaluation checks combined."""

    derivative: S
    rates: Mapping[str, Mapping[str, jax.Array]]
    check: StateCheck


@jax_dataclass
class TrialResult[S]:
    """A complete trial: the raw endpoint, its integrated ledger increments and every stage and endpoint check.

    `origin_failed` marks a failure of the first stage, which no shorter duration can cure.
    """

    state: S
    increments: Mapping[str, Mapping[str, jax.Array]]
    check: StateCheck
    origin_failed: jax.Array


class ETDCoefficients(NamedTuple):
    exponential: jax.Array
    half_exponential: jax.Array
    q: jax.Array
    f1: jax.Array
    f2: jax.Array
    f3: jax.Array


@dataclass(frozen=True)
class GuardedSystem[S]:
    """What the driver needs from a model: guarded stages, an endpoint check, the projection and its events.

    `stage` checks a state before evaluating it and validates the result; `check` only checks. `surfaces`
    evaluates every registered event surface at a state, and `observe_projection` records a quantity of
    each projection from its raw and projected endpoints.
    """

    stage: Callable[[S, IntegrationContext], StageResult[S]]
    check: Callable[[S, IntegrationContext], StateCheck]
    project: Callable[[S], S]
    diagonal: Callable[[S, IntegrationContext], jax.Array]
    registry: EventRegistry = EventRegistry(())
    surfaces: Callable[[S, IntegrationContext], jax.Array] | None = None
    observe_projection: Callable[[S, S], Mapping[str, jax.Array]] | None = None
    event_times: Callable[[S, IntegrationContext], jax.Array] | None = None


@dataclass(frozen=True)
class AdvanceBudget:
    """Static work limits per nominal substep: trials (accepted or rejected), located events, bisection steps, zero-time transitions."""

    attempts: int = 16
    events: int = 4
    location_iterations: int = 64
    transitions: int = 4


DEFAULT_BUDGET = AdvanceBudget()
Integrator = Literal["euler", "rk4", "etdrk4"]


@jax_dataclass
class _ReplayTape:
    contexts: IntegrationContext
    durations: jax.Array
    active: jax.Array
    project_after: jax.Array
    reset_before: jax.Array
    reset_after: jax.Array
    status: jax.Array


def state_check(result: CheckResult, continuation: tuple[bool, ...]) -> StateCheck:
    """Split ordered check flags into hard and continuation failures; `continuation` marks each flag."""
    mask = jnp.asarray(continuation, dtype=bool)
    return StateCheck(jnp.any(result.failed & ~mask), jnp.any(result.failed & mask), result.first_reason)


def euler_trial[S](system: GuardedSystem[S], state: S, context: IntegrationContext, h: jax.Array) -> TrialResult[S]:
    """One guarded stage and the explicit (forward) Euler update (Hairer, Nørsett & Wanner 1993, Solving ODEs I, §I.7).

    First order, so it suits only models whose convergence study shows the error is negligible at the chosen step;
    it costs one evaluation of the system per trial where RK4 costs four.
    """
    e1 = system.stage(state, context)
    raw = jax.lax.optimization_barrier(_tree_add(state, _tree_scale(e1.derivative, h)))
    def scale_rate(rate: jax.Array):
        return rate * h

    increments = jax.tree.map(scale_rate, e1.rates)
    checks = _first_failure((e1.check, system.check(raw, context)))
    return TrialResult(raw, increments, checks, e1.check.hard)


def rk4_trial[S](system: GuardedSystem[S], state: S, context: IntegrationContext, h: jax.Array) -> TrialResult[S]:
    """The sole RK4 kernel: four guarded stages from `state` over `h`, combined in the classical expression order."""
    e1 = system.stage(state, context)
    e2 = system.stage(_tree_add(state, _tree_scale(e1.derivative, h * 0.5)), context)
    e3 = system.stage(_tree_add(state, _tree_scale(e2.derivative, h * 0.5)), context)
    e4 = system.stage(_tree_add(state, _tree_scale(e3.derivative, h)), context)
    dy = rk4_weighted_rate(e1.derivative, e2.derivative, e3.derivative, e4.derivative)
    # The barrier keeps guard and bookkeeping consumers from changing how XLA fuses, and so rounds, the update.
    raw = jax.lax.optimization_barrier(_tree_add(state, _tree_scale(dy, h)))
    increments = segment_integral(e1.rates, e2.rates, e3.rates, e4.rates, h)
    checks = _first_failure((e1.check, e2.check, e3.check, e4.check, system.check(raw, context)))
    return TrialResult(raw, increments, checks, e1.check.hard)


def etdrk4_trial[S](
    system: GuardedSystem[S],
    state: S,
    context: IntegrationContext,
    h: jax.Array,
    diagonal: jax.Array,
    coefficients: ETDCoefficients | None = None,
) -> TrialResult[S]:
    """Take one Cox–Matthews ETDRK4 trial using a frozen colored diagonal of the full RHS Jacobian."""
    flat_state, unravel = ravel_pytree(state)
    etd = _etd_coefficients(h, diagonal) if coefficients is None else coefficients

    def evaluate(values: jax.Array) -> tuple[StageResult[S], jax.Array]:
        result = system.stage(unravel(values), context)
        derivative = ravel_pytree(result.derivative)[0]
        return result, derivative - diagonal * values

    first, n1 = evaluate(flat_state)
    a = etd.half_exponential * flat_state + etd.q * n1
    second, n2 = evaluate(a)
    b = etd.half_exponential * flat_state + etd.q * n2
    third, n3 = evaluate(b)
    c = etd.half_exponential * a + etd.q * (2 * n3 - n1)
    fourth, n4 = evaluate(c)
    raw = unravel(
        etd.exponential * flat_state + etd.f1 * n1 + 2 * etd.f2 * (n2 + n3) + etd.f3 * n4
    )
    increments = _etdrk4_ledger_increment(
        system,
        context,
        unravel,
        flat_state,
        a,
        b,
        c,
        n1,
        n2,
        n3,
        n4,
        diagonal,
        h,
        (first.rates, second.rates, third.rates, fourth.rates),
    )
    checks = _first_failure((first.check, second.check, third.check, fourth.check, system.check(raw, context)))
    return TrialResult(raw, increments, checks, first.check.hard)


def _etdrk4_ledger_increment[S](
    system: GuardedSystem[S],
    context: IntegrationContext,
    unravel: Callable[[jax.Array], S],
    state: jax.Array,
    second_state: jax.Array,
    third_state: jax.Array,
    fourth_state: jax.Array,
    n1: jax.Array,
    n2: jax.Array,
    n3: jax.Array,
    n4: jax.Array,
    diagonal: jax.Array,
    h: jax.Array,
    rates: tuple[
        Mapping[str, Mapping[str, jax.Array]],
        Mapping[str, Mapping[str, jax.Array]],
        Mapping[str, Mapping[str, jax.Array]],
        Mapping[str, Mapping[str, jax.Array]],
    ],
) -> Mapping[str, Mapping[str, jax.Array]]:
    """Integrate ledger rates as augmented ETD state components, including state-to-rate coupling."""
    first_rates, second_rates, third_rates, fourth_rates = rates
    if not first_rates:
        return first_rates

    z = h * diagonal
    phi1, phi2, phi3 = _phi_functions(z)
    divided_f1, divided_f2, divided_f3 = _etdrk4_divided_coefficients(z, phi1, phi2, phi3)
    directions = jnp.stack(
        (
            state,
            second_state,
            third_state,
            fourth_state,
            h * phi1 * state,
            h**2 * divided_f1 * n1,
            h**2 * divided_f2 * (n2 + n3),
            h**2 * divided_f3 * n4,
        )
    )

    def flat_rates(values: jax.Array) -> jax.Array:
        return ravel_pytree(system.stage(unravel(values), context).rates)[0]

    def rate_sensitivity(direction: jax.Array) -> jax.Array:
        return jax.jvp(flat_rates, (state,), (direction,))[1]

    rate_sensitivities = jax.vmap(rate_sensitivity)(directions)
    _, unravel_rates = ravel_pytree(first_rates)
    first_flat, _ = ravel_pytree(first_rates)
    second_flat, _ = ravel_pytree(second_rates)
    third_flat, _ = ravel_pytree(third_rates)
    fourth_flat, _ = ravel_pytree(fourth_rates)
    weights = h * jnp.asarray((1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0), dtype=state.dtype)
    rk4_rates = jnp.sum(jnp.stack((first_flat, second_flat, third_flat, fourth_flat)) * weights[:, None], axis=0)
    linearized_rates = jnp.sum(rate_sensitivities[:4] * weights[:, None], axis=0)
    coupling = (
        rate_sensitivities[4]
        + rate_sensitivities[5]
        + 2.0 * rate_sensitivities[6]
        + rate_sensitivities[7]
    )
    return unravel_rates(rk4_rates - linearized_rates + coupling)


def _etd_coefficients(h: jax.Array, diagonal: jax.Array) -> ETDCoefficients:
    z = h * diagonal
    exponential = jnp.exp(z)
    half_exponential = jnp.exp(z / 2)
    phi1, phi2, phi3 = _phi_functions(z)
    q = 0.5 * h * _phi_functions(z / 2)[0]
    f1 = h * (phi1 - 3 * phi2 + 4 * phi3)
    f2 = h * (phi2 - 2 * phi3)
    f3 = h * (4 * phi3 - phi2)
    return ETDCoefficients(exponential, half_exponential, q, f1, f2, f3)


def _etdrk4_divided_coefficients(
    z: jax.Array,
    phi1: jax.Array,
    phi2: jax.Array,
    phi3: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    safe_z = jnp.where(jnp.abs(z) < 1e-3, jnp.ones_like(z), z)
    f1 = phi1 - 3.0 * phi2 + 4.0 * phi3
    f2 = phi2 - 2.0 * phi3
    f3 = 4.0 * phi3 - phi2
    divided_f1 = (f1 - 1.0 / 6.0) / safe_z
    divided_f2 = (f2 - 1.0 / 6.0) / safe_z
    divided_f3 = (f3 - 1.0 / 6.0) / safe_z
    small = jnp.abs(z) < 1e-3
    divided_f1 = jnp.where(small, 1.0 / 6.0 + 3.0 * z / 40.0 + z**2 / 45.0 + 5.0 * z**3 / 1008.0, divided_f1)
    divided_f2 = jnp.where(small, 1.0 / 12.0 + z / 40.0 + z**2 / 180.0 + z**3 / 1008.0, divided_f2)
    divided_f3 = jnp.where(small, -z / 120.0 - z**2 / 360.0 - z**3 / 1680.0, divided_f3)
    return divided_f1, divided_f2, divided_f3


def _phi_functions(z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    small = jnp.abs(z) < 1e-3
    safe_z = jnp.where(small, jnp.ones_like(z), z)
    phi1 = jnp.expm1(z) / safe_z
    phi2 = (phi1 - 1) / safe_z
    phi3 = (phi2 - 0.5) / safe_z
    phi1 = jnp.where(small, 1 + z / 2 + z**2 / 6 + z**3 / 24 + z**4 / 120, phi1)
    phi2 = jnp.where(small, 0.5 + z / 6 + z**2 / 24 + z**3 / 120 + z**4 / 720, phi2)
    phi3 = jnp.where(small, 1 / 6 + z / 24 + z**2 / 120 + z**3 / 720 + z**4 / 5040, phi3)
    return phi1, phi2, phi3


def colored_jvp_diagonal(
    flat_derivative: Callable[[jax.Array], jax.Array],
    flat_state: jax.Array,
    colors: tuple[int, ...] | None = None,
) -> jax.Array:
    """Estimate a Jacobian diagonal with simultaneous JVP directions grouped by color."""
    state_colors = tuple(range(flat_state.size)) if colors is None else colors
    if len(state_colors) != flat_state.size:
        raise ValueError(f"color map has {len(state_colors)} entries for state size {flat_state.size}")
    color_ids = tuple(sorted(set(state_colors)))
    directions = jnp.asarray(
        [[float(color == color_id) for color in state_colors] for color_id in color_ids], dtype=flat_state.dtype
    )
    color_indices = jnp.asarray([color_ids.index(color) for color in state_colors], dtype=jnp.int32)
    coordinates = jnp.arange(flat_state.size)

    def jvp(direction: jax.Array) -> jax.Array:
        return jax.jvp(flat_derivative, (flat_state,), (direction,))[1]

    products = jax.vmap(jvp)(directions)
    return products[color_indices, coordinates]


def full_jvp_diagonal[S](
    stage: Callable[[S, IntegrationContext], StageResult[S]], colors: tuple[int, ...] | None = None
) -> Callable[[S, IntegrationContext], jax.Array]:
    """Build the colored full-stage Jacobian diagonal callback used by ETDRK4."""

    def diagonal(state: S, context: IntegrationContext) -> jax.Array:
        flat_state, unravel = ravel_pytree(state)

        def flat_derivative(values: jax.Array) -> jax.Array:
            return ravel_pytree(stage(unravel(values), context).derivative)[0]

        return colored_jvp_diagonal(flat_derivative, flat_state, colors)

    return diagonal


def _trial[S](
    system: GuardedSystem[S],
    state: S,
    context: IntegrationContext,
    h: jax.Array,
    integrator: Integrator,
    diagonal: jax.Array | None = None,
    coefficients: ETDCoefficients | None = None,
    coefficient_step: jax.Array | None = None,
) -> TrialResult[S]:
    if integrator == "euler":
        return euler_trial(system, state, context, h)
    if integrator == "rk4":
        return rk4_trial(system, state, context, h)
    if diagonal is None:
        raise ValueError("ETDRK4 requires a diagonal refreshed for this advance")
    if coefficients is not None and coefficient_step is not None:
        def reuse(_: None) -> ETDCoefficients:
            return coefficients

        def recompute(_: None) -> ETDCoefficients:
            return _etd_coefficients(h, diagonal)

        coefficients = jax.lax.cond(
            h == coefficient_step,
            reuse,
            recompute,
            None,
        )
    return etdrk4_trial(system, state, context, h, diagonal, coefficients)


def _advance_impl[S](
    system: GuardedSystem[S],
    state: S,
    context: IntegrationContext,
    dt: jax.Array | float,
    substeps: int,
    budget: AdvanceBudget,
    integrator: Integrator,
    record: bool,
    capture_substeps: bool = False,
) -> tuple[AdvanceResult[S], _ReplayTape]:
    """Advance over `dt` in `substeps` nominal substeps, each `dt / substeps` unless a guard or an event splits it.

    The result holds the last accepted state, the accepted duration (exactly `dt` on success), the
    status, the accepted quadratures and the context to pass to the next call. On failure the state is
    accepted progress only, never a rejected trial, and its completed time says how far it got.
    """
    dt = jnp.asarray(dt)
    sub_dt = dt / substeps
    if integrator not in ("euler", "rk4", "etdrk4"):
        raise ValueError(f"unknown integrator {integrator!r}")
    nominal_diagonal = system.diagonal(state, context) if integrator == "etdrk4" else None
    nominal_coefficients = _etd_coefficients(sub_dt, nominal_diagonal) if nominal_diagonal is not None else None
    zero = jnp.zeros((), jnp.int32)
    # The primal-only call never replays, so it carries an empty tape instead of copying a full one through every loop.
    tape = _empty_replay_tape(
        context,
        sub_dt,
        substeps * (budget.attempts + budget.events + 1) if record else 0,
        len(system.registry.events),
    )

    initial = system.check(state, context)
    start = _Progress(
        state=state,
        context=context,
        quadratures=_zero_quadratures(
            system, state, context, sub_dt, integrator, nominal_diagonal, nominal_coefficients
        ),
        status=jnp.where(initial.hard | initial.continuation, AdvanceStatus.INVALID_INITIAL_STATE, AdvanceStatus.SUCCESS).astype(jnp.int32),
        reason=initial.reason.astype(jnp.int32),
        event_index=jnp.full((), -1, jnp.int32),
        completed=jnp.zeros_like(sub_dt),
        retries=zero,
        segments=zero,
        location_iterations=zero,
        transitions=zero,
        tape=tape,
        tape_index=zero,
    )

    nominal_step = _nominal_substep(system, sub_dt, budget, integrator, nominal_diagonal, nominal_coefficients)
    if capture_substeps:
        def capture_step(progress: _Progress[S], index: jax.Array) -> tuple[_Progress[S], tuple[S, IntegrationContext, Mapping[str, Mapping[str, jax.Array]]]]:
            next_progress = nominal_step(index, progress)
            return next_progress, (next_progress.state, next_progress.context, next_progress.quadratures)

        end, (substep_states, substep_contexts, substep_quadratures) = jax.lax.scan(
            capture_step, start, jnp.arange(substeps, dtype=jnp.int32)
        )
    else:
        end = jax.lax.fori_loop(0, substeps, nominal_step, start)
        substep_states = None
        substep_contexts = None
        substep_quadratures = None
    succeeded = end.status == AdvanceStatus.SUCCESS
    result = AdvanceResult(
        state=end.state,
        completed_time_h=jnp.where(succeeded, dt, end.completed),
        status=end.status,
        quadratures=end.quadratures,
        context=end.context,
        checks=AdvanceChecks(end.reason, end.event_index, end.retries, end.segments, end.location_iterations, end.transitions),
        substep_states=substep_states,
        substep_contexts=substep_contexts,
        substep_quadratures=substep_quadratures,
    )
    return result, replace(
        _carry_replay_context(end.tape, end.tape_index, end.context), status=end.status
    )


def advance[S](
    system: GuardedSystem[S],
    state: S,
    context: IntegrationContext,
    dt: jax.Array | float,
    substeps: int,
    budget: AdvanceBudget = DEFAULT_BUDGET,
    integrator: Integrator = "rk4",
    *,
    capture_substeps: bool = False,
) -> AdvanceResult[S]:
    """Advance with a pending-driven primal and replay accepted segments for reverse-mode tangents.

    Captured substep histories are auxiliary diagnostic outputs; the custom replay derivative applies to
    the final advance result, while history arrays have zero tangents.
    """
    system = replace(system, stage=jax.jit(system.stage))
    duration = jnp.asarray(dt)
    capacity = substeps * (budget.attempts + budget.events + 1)
    tape_template = _empty_replay_tape(context, duration, capacity, len(system.registry.events))
    sub_dt = duration / substeps
    diagonal = system.diagonal(state, context) if integrator == "etdrk4" else None
    coefficients = _etd_coefficients(sub_dt, diagonal) if diagonal is not None else None
    quadratures_template = _zero_quadratures(
        system, state, context, sub_dt, integrator, diagonal, coefficients
    )

    def while_driver(
        current: S, modes: IntegrationContext, interval: jax.Array
    ) -> tuple[AdvanceResult[S], _ReplayTape]:
        return _advance_impl(
            system, current, modes, interval, substeps, budget, integrator, record=False,
            capture_substeps=capture_substeps,
        )

    def recording_driver(
        current: S, modes: IntegrationContext, interval: jax.Array
    ) -> tuple[AdvanceResult[S], _ReplayTape]:
        return _advance_impl(
            system, current, modes, interval, substeps, budget, integrator, record=True,
            capture_substeps=capture_substeps,
        )

    def replay_driver(
        current: S,
        modes: IntegrationContext,
        interval: jax.Array,
        tape: _ReplayTape,
        quadratures: Mapping[str, Mapping[str, jax.Array]],
        status: jax.Array,
    ) -> tuple[S, Mapping[str, Mapping[str, jax.Array]], jax.Array]:
        return _replay_accepted_path(
            system, current, modes, interval, tape, quadratures, status,
            substeps, integrator, diagonal,
        )

    while_fn, while_closed = jax.closure_convert(while_driver, state, context, duration)
    recording_fn, _ = jax.closure_convert(recording_driver, state, context, duration)
    replay_fn, replay_closed = jax.closure_convert(
        replay_driver,
        state,
        context,
        duration,
        tape_template,
        quadratures_template,
        jnp.zeros((), jnp.int32),
    )

    @jax.custom_jvp
    def differentiated_advance(
        current: S,
        modes: IntegrationContext,
        interval: jax.Array,
        while_values: tuple[jax.Array, ...],
        replay_values: tuple[jax.Array, ...],
    ) -> AdvanceResult[S]:
        result, _ = while_fn(current, modes, interval, *while_values)
        return result

    @differentiated_advance.defjvp
    def differentiated_advance_jvp(
        primals: tuple[S, IntegrationContext, jax.Array, tuple[jax.Array, ...], tuple[jax.Array, ...]],
        tangents: tuple[S, IntegrationContext, jax.Array, tuple[jax.Array, ...], tuple[jax.Array, ...]],
    ) -> tuple[AdvanceResult[S], AdvanceResult[S]]:
        current, modes, interval, while_values, replay_values = primals
        current_dot, modes_dot, interval_dot, _, replay_values_dot = tangents
        primal, tape = recording_fn(current, modes, interval, *while_values)

        def replay_with_closures(
            current_value: S,
            mode_values: IntegrationContext,
            interval_value: jax.Array,
            path_value: _ReplayTape,
            quadrature_values: Mapping[str, Mapping[str, jax.Array]],
            status_value: jax.Array,
            closed_values: tuple[jax.Array, ...],
        ) -> tuple[S, Mapping[str, Mapping[str, jax.Array]], jax.Array]:
            return replay_fn(
                current_value, mode_values, interval_value, path_value,
                quadrature_values, status_value, *closed_values,
            )

        _, replay_tangent = jax.jvp(
            replay_with_closures,
            (
                current, modes, interval, tape, primal.quadratures, primal.status,
                replay_values,
            ),
            (
                current_dot, modes_dot, interval_dot, _zero_tangent_tree(tape),
                _zero_tangent_tree(primal.quadratures), _zero_tangent_tree(primal.status),
                replay_values_dot,
            ),
        )
        state_dot, quadratures_dot, completed_dot = replay_tangent
        tangent = AdvanceResult(
            state=state_dot,
            completed_time_h=completed_dot,
            status=_zero_tangent_tree(primal.status),
            quadratures=quadratures_dot,
            context=_zero_tangent_tree(primal.context),
            checks=_zero_tangent_tree(primal.checks),
            substep_states=_zero_tangent_tree(primal.substep_states),
            substep_contexts=_zero_tangent_tree(primal.substep_contexts),
            substep_quadratures=_zero_tangent_tree(primal.substep_quadratures),
        )
        return primal, tangent

    return differentiated_advance(
        state, context, duration, tuple(while_closed), tuple(replay_closed)
    )


def _empty_replay_tape(
    context: IntegrationContext,
    duration: jax.Array,
    capacity: int,
    event_count: int,
) -> _ReplayTape:
    def broadcast_context(value: jax.Array) -> jax.Array:
        return jnp.broadcast_to(value, (capacity, *value.shape))

    return _ReplayTape(
        contexts=jax.tree.map(broadcast_context, context),
        durations=jnp.zeros((capacity,), duration.dtype),
        active=jnp.zeros((capacity,), bool),
        project_after=jnp.zeros((capacity,), bool),
        reset_before=jnp.zeros((capacity, event_count), bool),
        reset_after=jnp.zeros((capacity, event_count), bool),
        status=jnp.zeros((), jnp.int32),
    )


def _carry_replay_context(
    tape: _ReplayTape,
    active_slots: jax.Array,
    context: IntegrationContext,
) -> _ReplayTape:
    if not tape.durations.shape[0]:
        return tape
    inactive = jnp.arange(tape.durations.shape[0]) >= active_slots

    def carry(array: jax.Array, value: jax.Array) -> jax.Array:
        mask = inactive.reshape((inactive.shape[0],) + (1,) * (array.ndim - 1))
        return jnp.where(mask, jnp.broadcast_to(value, array.shape), array)

    return replace(tape, contexts=jax.tree.map(carry, tape.contexts, context))


def _zero_tangent_tree[T](tree: T) -> T:
    def zero(value: jax.Array) -> jax.Array:
        dtype = value.dtype if jnp.issubdtype(value.dtype, jnp.inexact) else jax.dtypes.float0
        return jnp.zeros(value.shape, dtype)

    return jax.tree.map(zero, tree)


def _replay_accepted_path[S](
    system: GuardedSystem[S],
    state: S,
    initial_context: IntegrationContext,
    interval: jax.Array,
    tape: _ReplayTape,
    quadratures_template: Mapping[str, Mapping[str, jax.Array]],
    status: jax.Array,
    substeps: int,
    integrator: Integrator,
    diagonal: jax.Array | None,
) -> tuple[S, Mapping[str, Mapping[str, jax.Array]], jax.Array]:
    initial_quadratures = jax.tree.map(jnp.zeros_like, quadratures_template)
    initial_completed = jnp.zeros_like(interval)

    def endpoint(start: S, context: IntegrationContext, step: jax.Array) -> jax.Array:
        return _surfaces(
            system,
            _trial(system, start, context, step, integrator, diagonal).state,
            context,
            step,
        )

    if system.registry.events:
        endpoint, endpoint_values = jax.closure_convert(endpoint, state, initial_context, interval)
    else:
        endpoint_values = ()

    if system.registry.events:
        def event_duration_with_events(
            origin: S,
            modes: IntegrationContext,
            duration: jax.Array,
            selected: jax.Array,
            values: Sequence[jax.Array],
        ) -> jax.Array:
            fixed_step = jax.lax.stop_gradient(duration)
            state_surface = endpoint(origin, modes, fixed_step, *values)
            state_surface_dot = state_surface - jax.lax.stop_gradient(state_surface)

            def duration_surface(step: jax.Array) -> jax.Array:
                return endpoint(
                    jax.tree.map(jax.lax.stop_gradient, origin),
                    jax.tree.map(jax.lax.stop_gradient, modes),
                    step,
                    *jax.tree.map(jax.lax.stop_gradient, values),
                )

            _, duration_surface_rate = jax.jvp(
                duration_surface,
                (fixed_step,),
                (jnp.ones_like(fixed_step),),
            )
            weights = selected.astype(duration.dtype)
            denominator = jnp.sum(jnp.square(weights * duration_surface_rate))
            numerator = jnp.sum(weights * duration_surface_rate * state_surface_dot)
            implicit_duration_delta = -numerator / jnp.where(denominator > 0.0, denominator, 1.0)
            return fixed_step + jnp.where(
                jnp.any(selected),
                implicit_duration_delta,
                duration - fixed_step,
            )
        event_duration = event_duration_with_events
    else:
        def event_duration_without_events(
            origin: S,
            modes: IntegrationContext,
            duration: jax.Array,
            selected: jax.Array,
            values: Sequence[jax.Array],
        ) -> jax.Array:
            del origin, modes, selected, values
            return duration
        event_duration = event_duration_without_events

    if system.registry.events:
        @jax.custom_jvp
        def boundary_duration_with_events(
            duration: jax.Array,
            event_offset: jax.Array,
            nominal_duration: jax.Array,
            boundary: jax.Array,
        ) -> jax.Array:
            del event_offset, nominal_duration, boundary
            return duration

        @boundary_duration_with_events.defjvp
        def boundary_duration_jvp(
            primals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            tangents: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            duration, event_offset, nominal_duration, boundary = primals
            duration_dot, event_offset_dot, nominal_duration_dot, _ = tangents
            duration_dot = jnp.where(boundary, nominal_duration_dot - event_offset_dot, duration_dot)
            return duration, duration_dot
        boundary_duration = boundary_duration_with_events
    else:
        def boundary_duration_without_events(
            duration: jax.Array,
            event_offset: jax.Array,
            nominal_duration: jax.Array,
            boundary: jax.Array,
        ) -> jax.Array:
            del event_offset, nominal_duration, boundary
            return duration
        boundary_duration = boundary_duration_without_events

    def replay(
        carry: tuple[S, Mapping[str, Mapping[str, jax.Array]], jax.Array, jax.Array],
        item: tuple[IntegrationContext, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[S, Mapping[str, Mapping[str, jax.Array]], jax.Array, jax.Array], None]:
        current, quadratures, completed, event_offset = carry
        modes, duration, active, project_after, reset_before, reset_after = item
        current = system.registry.reset(reset_before, current)
        nominal_duration = interval / substeps
        nonzero_nominal = nominal_duration != 0.0
        safe_nominal = jnp.where(nonzero_nominal, nominal_duration, jnp.ones_like(nominal_duration))
        fraction = jnp.where(nonzero_nominal, duration / safe_nominal, jnp.ones_like(duration))
        path_fraction = jax.lax.stop_gradient(fraction)
        differentiated_duration = path_fraction * nominal_duration
        step = jnp.where(
            active,
            jax.lax.stop_gradient(duration)
            + (differentiated_duration - jax.lax.stop_gradient(differentiated_duration)),
            jnp.zeros_like(duration),
        )

        origin = current
        step = event_duration(origin, modes, step, reset_after, endpoint_values)
        step = boundary_duration(
            step, event_offset, nominal_duration, project_after & ~jnp.any(reset_after)
        )
        trial = _trial(system, origin, modes, step, integrator, diagonal)
        advanced = _tree_where(active, trial.state, origin)
        advanced = system.registry.reset(reset_after, advanced)
        ledgers = _commit(quadratures, trial.increments, active)
        projected = system.project(advanced)
        if system.observe_projection is not None:
            observed = system.observe_projection(advanced, projected)
            projection = jax.tree.map(jnp.add, ledgers[PROJECTION], observed)
            ledgers = {**ledgers, PROJECTION: _tree_where(active & project_after, projection, ledgers[PROJECTION])}
        advanced = _tree_where(active & project_after, projected, advanced)
        completed = completed + step
        event_offset = jnp.where(
            project_after,
            jnp.zeros_like(event_offset),
            event_offset + step - jax.lax.stop_gradient(step),
        )
        return (advanced, ledgers, completed, event_offset), None

    final, _ = jax.lax.scan(
        replay,
        (state, initial_quadratures, initial_completed, jnp.zeros_like(interval)),
        (
            tape.contexts,
            tape.durations,
            tape.active,
            tape.project_after,
            tape.reset_before,
            tape.reset_after,
        ),
    )
    current, quadratures, completed, _ = final
    completed = jnp.where(status == AdvanceStatus.SUCCESS, interval, completed)
    return current, quadratures, completed


def advance_ode[S](
    derivative: Callable[[S], S],
    project: Callable[[S], S],
    state: S,
    dt: jax.Array | float,
    substeps: int,
    observe_projection: Callable[[S, S], Mapping[str, jax.Array]] | None = None,
    budget: AdvanceBudget = DEFAULT_BUDGET,
    integrator: Integrator = "rk4",
) -> AdvanceResult[S]:
    """Advance a bare derivative through the same guarded driver; its only domain is a finite state.

    Stages are not checked one by one: a nonfinite stage poisons the trial endpoint, whose check rejects it.
    """

    def check(current: S, context: IntegrationContext) -> StateCheck:
        bad = _nonfinite(current)
        return StateCheck(bad, jnp.zeros((), bool), jnp.where(bad, 1, NO_REASON).astype(jnp.int32))

    def stage(current: S, context: IntegrationContext) -> StageResult[S]:
        unchecked = jnp.zeros((), bool)
        return StageResult(derivative(current), {}, StateCheck(unchecked, unchecked, jnp.asarray(NO_REASON, jnp.int32)))

    system = GuardedSystem(stage, check, project, full_jvp_diagonal(stage), observe_projection=observe_projection)
    return advance(system, state, IntegrationContext({}), dt, substeps, budget, integrator)


@jax_dataclass
class _Progress[S]:
    state: S
    context: IntegrationContext
    quadratures: Mapping[str, Mapping[str, jax.Array]]
    status: jax.Array
    reason: jax.Array
    event_index: jax.Array
    completed: jax.Array
    retries: jax.Array
    segments: jax.Array
    location_iterations: jax.Array
    transitions: jax.Array
    tape: _ReplayTape
    tape_index: jax.Array


@jax_dataclass
class _Segment[S]:
    state: S
    context: IntegrationContext
    quadratures: Mapping[str, Mapping[str, jax.Array]]
    remaining: jax.Array
    h_try: jax.Array
    accepted: jax.Array
    done: jax.Array
    status: jax.Array
    reason: jax.Array
    event_index: jax.Array
    events: jax.Array
    retries: jax.Array
    segments: jax.Array
    location_iterations: jax.Array
    transitions: jax.Array
    tape: _ReplayTape
    tape_index: jax.Array


def _keep[T](value: T) -> T:
    return value


def _nominal_substep[S](
    system: GuardedSystem[S],
    sub_dt: jax.Array,
    budget: AdvanceBudget,
    integrator: Integrator,
    nominal_diagonal: jax.Array | None,
    nominal_coefficients: ETDCoefficients | None,
) -> Callable[[int | jax.Array, _Progress[S]], _Progress[S]]:
    """One nominal substep: bounded segment attempts from the accepted state, then the projection once.

    Without events the first trial, over exactly `sub_dt`, runs outside any conditional and the bounded
    retries only when it is rejected: wrapping the ordinary trial in control flow changes how XLA fuses
    and rounds it, and the ordinary path must reproduce the unguarded RK4 bit for bit.
    """

    def attempt(current: _Segment[S]) -> _Segment[S]:
        active = ~current.done & (current.status == AdvanceStatus.SUCCESS)
        attempted = _attempt(
            system, budget, integrator, nominal_diagonal, nominal_coefficients, sub_dt
        )(current)
        return _tree_where(active, attempted, current)

    def segments(segment: _Segment[S]) -> _Segment[S]:
        def pending(carry: tuple[jax.Array, _Segment[S]]) -> jax.Array:
            index, current = carry
            return (index < budget.attempts) & ~current.done & (current.status == AdvanceStatus.SUCCESS)

        def while_attempt(carry: tuple[jax.Array, _Segment[S]]) -> tuple[jax.Array, _Segment[S]]:
            index, current = carry
            return index + 1, attempt(current)

        _, result = jax.lax.while_loop(
            pending, while_attempt, (jnp.zeros((), jnp.int32), segment)
        )
        return result

    def run(_: int | jax.Array, progress: _Progress[S]) -> _Progress[S]:
        active = progress.status == AdvanceStatus.SUCCESS
        start = _Segment(
            state=progress.state,
            context=progress.context,
            quadratures=progress.quadratures,
            remaining=sub_dt,
            h_try=sub_dt,
            accepted=jnp.zeros_like(sub_dt),
            done=~active,
            status=progress.status,
            reason=progress.reason,
            event_index=progress.event_index,
            events=jnp.zeros((), jnp.int32),
            retries=progress.retries,
            segments=progress.segments,
            location_iterations=progress.location_iterations,
            transitions=progress.transitions,
            tape=progress.tape,
            tape_index=progress.tape_index,
        )
        if system.registry.events:
            end = segments(start)
        else:
            first = _trial(
                system,
                progress.state,
                progress.context,
                sub_dt,
                integrator,
                nominal_diagonal,
                nominal_coefficients,
                sub_dt,
            )
            first_ok = ~first.check.hard & ~first.check.continuation
            tried = _commit_or_reject(replace(start, segments=start.segments + 1), first, sub_dt, first_ok)
            tried = replace(tried, done=tried.done | ~active)
            end = segments(tried)

        unfinished = (end.status == AdvanceStatus.SUCCESS) & ~end.done
        status = jnp.where(unfinished, AdvanceStatus.RETRY_EXHAUSTED, end.status)
        completed = progress.completed + end.accepted

        projected = system.project(end.state)
        projection_check = system.check(projected, end.context)
        projection_failed = projection_check.hard | projection_check.continuation
        quadratures = end.quadratures
        if system.observe_projection is not None:
            observed = system.observe_projection(end.state, projected)
            quadratures = {**quadratures, PROJECTION: jax.tree.map(jnp.add, quadratures[PROJECTION], observed)}

        finished = status == AdvanceStatus.SUCCESS
        accepted = finished & ~projection_failed
        tape = _mark_projection(end.tape, end.tape_index, accepted)
        advanced = _Progress(
            state=_tree_where(accepted, projected, end.state),
            context=end.context,
            quadratures=_tree_where(accepted, quadratures, end.quadratures),
            status=jnp.where(finished & projection_failed, AdvanceStatus.INVALID_STAGE, status).astype(jnp.int32),
            reason=jnp.where(finished & projection_failed, projection_check.reason, end.reason).astype(jnp.int32),
            event_index=end.event_index,
            completed=jnp.where(accepted, progress.completed + sub_dt, completed),
            retries=end.retries,
            segments=end.segments,
            location_iterations=end.location_iterations,
            transitions=end.transitions,
            tape=tape,
            tape_index=end.tape_index,
        )
        return _tree_where(active, advanced, progress)

    return run


def _attempt[S](
    system: GuardedSystem[S],
    budget: AdvanceBudget,
    integrator: Integrator,
    diagonal: jax.Array | None,
    nominal_coefficients: ETDCoefficients | None,
    nominal_step: jax.Array,
) -> Callable[[_Segment[S]], _Segment[S]]:
    """One trial from the accepted state: commit it, split it at the earliest event, or reject and halve it."""
    registry = system.registry

    def trial_from(segment: _Segment[S]) -> _Segment[S]:
        h = jnp.minimum(segment.h_try, segment.remaining)
        event_times = (
            system.event_times(segment.state, segment.context)
            if system.event_times is not None
            else jnp.full((len(registry.events),), jnp.inf)
        )
        active_events = registry.active(segment.context)
        scheduled_now = active_events & (event_times <= 0.0)

        def at_scheduled_now(current: _Segment[S]) -> _Segment[S]:
            applied = _apply_events(registry, budget, current, scheduled_now, jnp.argmax(scheduled_now))
            return replace(
                applied,
                tape=_mark_event_resets(applied.tape, applied.tape_index, scheduled_now, before=True),
            )

        def continue_trial(current: _Segment[S]) -> _Segment[S]:
            return _trial_from_duration(current, h, event_times, active_events)

        if registry.events:
            return jax.lax.cond(
                jnp.any(scheduled_now),
                at_scheduled_now,
                continue_trial,
                segment,
            )
        return _trial_from_duration(segment, h, event_times, active_events)

    def _trial_from_duration(
        segment: _Segment[S],
        h: jax.Array,
        event_times: jax.Array,
        active_events: jax.Array,
    ) -> _Segment[S]:
        scheduled_h = jnp.min(jnp.where(active_events, event_times, jnp.inf)) if registry.events else jnp.inf
        h = jnp.minimum(h, scheduled_h)
        scheduled_at_endpoint = active_events & (event_times <= h)
        trial = _trial(
            system,
            segment.state,
            segment.context,
            h,
            integrator,
            diagonal,
            nominal_coefficients,
            nominal_step,
        )
        acceptable = ~trial.check.hard & ~trial.check.continuation
        if not registry.events:
            return _commit_or_reject(segment, trial, h, acceptable)

        surfaces = _surfaces(system, segment.state, segment.context, h)
        active = registry.active(segment.context) & ~trial.check.hard
        zero_time, crossing = _candidates(registry, active, surfaces, _surfaces(system, trial.state, segment.context, h))
        crossing = crossing & ~scheduled_at_endpoint

        def ordinary(current: _Segment[S]) -> _Segment[S]:
            committed = _commit_or_reject(current, trial, h, acceptable)

            def fire_scheduled(value: _Segment[S]) -> _Segment[S]:
                applied = _apply_events(
                    registry, budget, value, scheduled_at_endpoint, jnp.argmax(scheduled_at_endpoint)
                )
                return replace(
                    applied,
                    tape=_mark_event_resets(applied.tape, applied.tape_index, scheduled_at_endpoint, before=False),
                )

            return jax.lax.cond(
                acceptable & jnp.any(scheduled_at_endpoint),
                fire_scheduled,
                _keep,
                committed,
            )

        def at_once(current: _Segment[S]) -> _Segment[S]:
            return _apply_events(registry, budget, current, zero_time, jnp.argmax(zero_time))

        def split(current: _Segment[S]) -> _Segment[S]:
            return _locate_and_split(
                system,
                budget,
                current,
                h,
                surfaces,
                crossing,
                integrator,
                diagonal,
                scheduled_at_endpoint,
            )

        branch = jnp.where(jnp.any(zero_time), 1, jnp.where(jnp.any(crossing), 2, 0))
        normal = ordinary(segment)

        # Under vmap, switch lowers to selects; this loop skips event work when no lane needs it.
        def condition(carry: tuple[jax.Array, _Segment[S]]) -> jax.Array:
            iteration, _ = carry
            return (iteration == 0) & (branch != 0)

        def event_branch(carry: tuple[jax.Array, _Segment[S]]) -> tuple[jax.Array, _Segment[S]]:
            iteration, current = carry

            def preserve(current: _Segment[S]) -> _Segment[S]:
                return current

            updated = jax.lax.switch(branch, (preserve, at_once, split), current)
            return iteration + 1, updated

        _, event_result = jax.lax.while_loop(
            condition,
            event_branch,
            (jnp.zeros((), jnp.int32), segment),
        )
        return _tree_where(branch == 0, normal, event_result)

    def run(segment: _Segment[S]) -> _Segment[S]:
        segment = replace(segment, segments=segment.segments + 1)
        if not registry.events:
            return trial_from(segment)
        segment = _fire_past_events(system, budget, segment)
        return jax.lax.cond(segment.status == AdvanceStatus.SUCCESS, trial_from, _keep, segment)

    return run


def _commit_or_reject[S](segment: _Segment[S], trial: TrialResult[S], h: jax.Array, acceptable: jax.Array) -> _Segment[S]:
    remaining = segment.remaining - h
    tape, tape_index = _record_accepted_segment(
        segment.tape, segment.tape_index, segment.context, h, acceptable
    )
    return replace(
        segment,
        state=_tree_where(acceptable, trial.state, segment.state),
        quadratures=_commit(segment.quadratures, trial.increments, acceptable),
        remaining=jnp.where(acceptable, remaining, segment.remaining),
        h_try=jnp.where(acceptable, remaining, h * 0.5),
        accepted=jnp.where(acceptable, segment.accepted + h, segment.accepted),
        done=acceptable & (remaining <= 0),
        status=jnp.where(trial.origin_failed, AdvanceStatus.INVALID_STAGE, segment.status).astype(jnp.int32),
        reason=jnp.where(acceptable, segment.reason, trial.check.reason).astype(jnp.int32),
        retries=segment.retries + (~acceptable).astype(jnp.int32),
        tape=tape,
        tape_index=tape_index,
    )


def _record_accepted_segment(
    tape: _ReplayTape,
    index: jax.Array,
    context: IntegrationContext,
    duration: jax.Array,
    accepted: jax.Array,
) -> tuple[_ReplayTape, jax.Array]:
    if not tape.durations.shape[0]:
        return tape, index

    def record(array: jax.Array, value: jax.Array) -> jax.Array:
        previous = array[index]
        return array.at[index].set(jnp.where(accepted, value, previous))

    contexts = jax.tree.map(record, tape.contexts, context)
    durations = record(tape.durations, duration)
    active = tape.active.at[index].set(tape.active[index] | accepted)
    return replace(tape, contexts=contexts, durations=durations, active=active), index + accepted.astype(jnp.int32)


def _mark_projection(tape: _ReplayTape, index: jax.Array, projected: jax.Array) -> _ReplayTape:
    if not tape.durations.shape[0]:
        return tape
    last = jnp.maximum(index - 1, 0)
    mark = tape.project_after.at[last].set(tape.project_after[last] | projected)
    return replace(tape, project_after=mark)


def _mark_event_resets(tape: _ReplayTape, index: jax.Array, selected: jax.Array, before: bool) -> _ReplayTape:
    if not tape.durations.shape[0]:
        return tape
    target = tape.reset_before if before else tape.reset_after
    slot = index if before else jnp.maximum(index - 1, 0)
    marked = target.at[slot].set(target[slot] | selected)
    return replace(tape, reset_before=marked) if before else replace(tape, reset_after=marked)


def _commit(
    quadratures: Mapping[str, Mapping[str, jax.Array]], increments: Mapping[str, Mapping[str, jax.Array]], accepted: jax.Array
) -> dict[str, Mapping[str, jax.Array]]:
    """Add a trial's ledger increments when it is accepted; projection records accrue separately."""
    ledgers = {name: quadratures[name] for name in increments}
    return {**quadratures, **commit_if_accepted(ledgers, dict(increments), accepted)}


def _fire_past_events[S](system: GuardedSystem[S], budget: AdvanceBudget, segment: _Segment[S]) -> _Segment[S]:
    """Apply, at zero time, transitions whose surface already lies strictly past its crossing, as when inputs changed between calls."""
    registry = system.registry
    def past(state: S, context: IntegrationContext) -> jax.Array:
        return _past(registry, _surfaces(system, state, context, segment.remaining))

    chain = run_zero_time_chain(
        registry,
        segment.state,
        segment.context,
        lambda state, context: past(state, context),
        budget.transitions,
    )
    status = jnp.select(
        [chain.incompatible, chain.exhausted],
        [AdvanceStatus.EVENT_LOCATION_FAILED, AdvanceStatus.EVENT_BUDGET_EXHAUSTED],
        segment.status,
    )
    return replace(
        segment,
        state=chain.state,
        context=chain.context,
        tape=_mark_event_resets(segment.tape, segment.tape_index, chain.selected, before=True),
        status=status.astype(jnp.int32),
        transitions=segment.transitions + chain.transitions,
    )


def _locate_and_split[S](
    system: GuardedSystem[S],
    budget: AdvanceBudget,
    segment: _Segment[S],
    h: jax.Array,
    surfaces: jax.Array,
    crossing: jax.Array,
    integrator: Integrator,
    diagonal: jax.Array | None,
    scheduled_at_endpoint: jax.Array,
) -> _Segment[S]:
    """Bracket each crossing over complete trials from the accepted origin, then accept the segment ending at the earliest.

    The segment ends on the far side of the crossing when that endpoint is acceptable, and otherwise on
    the near side, so a crossed continuation boundary is never accepted.
    """
    registry = system.registry
    brackets = [
        _bracket(system, budget, segment, h, surfaces, crossing, index, integrator, diagonal)
        for index in range(len(registry.events))
    ]
    located = jnp.stack([(bracket.status == LocatorStatus.LOCATED) & crossing[index] for index, bracket in enumerate(brackets)])
    tie = min(event.spec.tolerance.time_h for event in registry.events)
    selection = select_earliest(located, jnp.stack([bracket.lower_h for bracket in brackets]), tie)
    upper_h = jnp.stack([bracket.upper_h for bracket in brackets])[selection.index]
    lower_h = jnp.stack([bracket.lower_h for bracket in brackets])[selection.index]

    upper = _trial(system, segment.state, segment.context, upper_h, integrator, diagonal)
    upper_ok = ~upper.check.hard & ~upper.check.continuation

    def far_side(_: None) -> TrialResult[S]:
        return upper

    def near_side(_: None) -> TrialResult[S]:
        return _trial(system, segment.state, segment.context, lower_h, integrator, diagonal)

    chosen = jax.lax.cond(upper_ok, far_side, near_side, None)
    chosen_ok = ~chosen.check.hard & ~chosen.check.continuation
    h_event = jnp.where(upper_ok, upper_h, lower_h)
    accepted = selection.any & chosen_ok
    remaining = segment.remaining - h_event
    tape, tape_index = _record_accepted_segment(
        segment.tape, segment.tape_index, segment.context, h_event, accepted
    )

    split = replace(
        segment,
        state=_tree_where(accepted, chosen.state, segment.state),
        quadratures=_commit(segment.quadratures, chosen.increments, accepted),
        remaining=jnp.where(accepted, remaining, segment.remaining),
        h_try=jnp.where(accepted, remaining, segment.h_try),
        accepted=jnp.where(accepted, segment.accepted + h_event, segment.accepted),
        status=jnp.where(accepted, segment.status, AdvanceStatus.EVENT_LOCATION_FAILED).astype(jnp.int32),
        reason=jnp.where(chosen_ok, segment.reason, chosen.check.reason).astype(jnp.int32),
        location_iterations=segment.location_iterations + sum((bracket.iterations for bracket in brackets), jnp.zeros((), jnp.int32)),
        tape=tape,
        tape_index=tape_index,
    )
    simultaneous = selection.simultaneous | (
        scheduled_at_endpoint & (jnp.abs(h_event - h) <= tie)
    )
    firing = simultaneous & accepted
    applied = _apply_events(registry, budget, split, firing, selection.index)
    applied = replace(
        applied,
        tape=_mark_event_resets(applied.tape, applied.tape_index, firing, before=False),
    )
    return replace(applied, done=accepted & (remaining <= 0) & (applied.status == AdvanceStatus.SUCCESS))


def _bracket[S](
    system: GuardedSystem[S],
    budget: AdvanceBudget,
    segment: _Segment[S],
    h: jax.Array,
    surfaces: jax.Array,
    crossing: jax.Array,
    index: int,
    integrator: Integrator,
    diagonal: jax.Array | None,
) -> Bracket:
    """Locate event `index` when it is a crossing candidate; every bisection sample is a full trial from the accepted origin."""
    event = system.registry.events[index]

    def trial(duration: jax.Array) -> Trial:
        candidate = _trial(system, segment.state, segment.context, duration, integrator, diagonal)
        return Trial(_surfaces(system, candidate.state, segment.context, duration)[index], ~candidate.check.hard)

    def locate(_: None) -> Bracket:
        return locate_crossing(trial, surfaces[index], h, event.spec.direction, event.spec.tolerance, budget.location_iterations)

    def skip(_: None) -> Bracket:
        return _no_crossing(h)

    return jax.lax.cond(crossing[index], locate, skip, None)


def _no_crossing(h: jax.Array) -> Bracket:
    zero = jnp.zeros_like(h)
    return Bracket(
        status=jnp.asarray(LocatorStatus.NO_CROSSING, jnp.int32),
        lower_h=zero,
        upper_h=h,
        lower_surface=zero,
        upper_surface=zero,
        event_h=zero,
        residual=zero,
        zero_time=jnp.zeros((), bool),
        iterations=jnp.zeros((), jnp.int32),
    )


def _apply_events[S](registry: EventRegistry, budget: AdvanceBudget, segment: _Segment[S], firing: jax.Array, index: jax.Array) -> _Segment[S]:
    """Apply firing event transitions in registry order, failing if two events collide or events run out."""
    context = segment.context
    for position in range(len(registry.events)):

        def apply(current: IntegrationContext, position: int = position) -> IntegrationContext:
            return registry.apply(jnp.asarray(position), current)

        context = jax.lax.cond(firing[position], apply, _keep, context)

    fired = jnp.any(firing)
    events = segment.events + fired.astype(jnp.int32)
    status = jnp.select(
        [registry.conflicts(firing), events > budget.events],
        [AdvanceStatus.EVENT_LOCATION_FAILED, AdvanceStatus.EVENT_BUDGET_EXHAUSTED],
        segment.status,
    )
    return replace(
        segment,
        state=registry.reset(firing, segment.state),
        context=context,
        status=jnp.where(segment.status == AdvanceStatus.SUCCESS, status, segment.status).astype(jnp.int32),
        event_index=jnp.where(fired, index, segment.event_index).astype(jnp.int32),
        events=events,
        transitions=segment.transitions + jnp.sum(firing).astype(jnp.int32),
    )


def _candidates(registry: EventRegistry, eligible: jax.Array, start: jax.Array, end: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Events firing at zero time (on their surface, leaving in their direction) and events crossing inside the trial."""
    zero_time, crossing = [], []
    for index, event in enumerate(registry.events):
        g0, g1 = start[index], end[index]
        on_surface = jnp.abs(g0) <= event.spec.tolerance.surface
        match event.spec.direction:
            case CrossingDirection.DOWN:
                leaves, armed = g1 < 0.0, g0 > 0.0
            case CrossingDirection.UP:
                leaves, armed = g1 > 0.0, g0 < 0.0
            case CrossingDirection.BOTH:
                leaves, armed = jnp.zeros((), bool), jnp.ones((), bool)
        zero_time.append(eligible[index] & on_surface & leaves)
        crossing.append(eligible[index] & ~on_surface & armed & (g0 * g1 <= 0.0))
    return jnp.stack(zero_time), jnp.stack(crossing)


def _past(registry: EventRegistry, surfaces: jax.Array) -> jax.Array:
    flags = []
    for index, event in enumerate(registry.events):
        g, tolerance = surfaces[index], event.spec.tolerance.surface
        match event.spec.direction:
            case CrossingDirection.DOWN:
                flags.append(g < -tolerance)
            case CrossingDirection.UP:
                flags.append(g > tolerance)
            case CrossingDirection.BOTH:
                flags.append(jnp.zeros((), bool))
    return jnp.stack(flags)


def _surfaces[S](system: GuardedSystem[S], state: S, context: IntegrationContext, like: jax.Array) -> jax.Array:
    if system.surfaces is None:
        raise ValueError("a system with events must evaluate their surfaces")
    return system.surfaces(state, context).astype(like.dtype)


def _zero_quadratures[S](
    system: GuardedSystem[S],
    state: S,
    context: IntegrationContext,
    h: jax.Array,
    integrator: Integrator,
    diagonal: jax.Array | None,
    coefficients: ETDCoefficients | None,
) -> dict[str, Mapping[str, jax.Array]]:
    def increments() -> Mapping[str, Mapping[str, jax.Array]]:
        return _trial(system, state, context, h, integrator, diagonal, coefficients, h).increments

    quadratures = dict(_zeros(jax.eval_shape(increments)))
    if system.observe_projection is not None:
        if PROJECTION in quadratures:
            raise ValueError(f"a ledger cannot be named {PROJECTION!r}")
        quadratures[PROJECTION] = _zeros(jax.eval_shape(system.observe_projection, state, state))
    return quadratures


def _zeros[T](shapes: T) -> T:
    def zeros(shape: jax.ShapeDtypeStruct) -> jax.Array:
        return jnp.zeros(shape.shape, shape.dtype)

    return jax.tree.map(zeros, shapes)


def _first_failure(checks: tuple[StateCheck, ...]) -> StateCheck:
    hard = jnp.stack([check.hard for check in checks])
    continuation = jnp.stack([check.continuation for check in checks])
    failing = hard | continuation
    reasons = jnp.stack([check.reason for check in checks])
    return StateCheck(jnp.any(hard), jnp.any(continuation), jnp.where(jnp.any(failing), reasons[jnp.argmax(failing)], NO_REASON).astype(jnp.int32))


def _nonfinite(tree: object) -> jax.Array:
    leaves = [jnp.any(~jnp.isfinite(leaf)) for leaf in jax.tree.leaves(tree)]
    return jnp.any(jnp.stack(leaves)) if leaves else jnp.zeros((), bool)


def _tree_where[T](condition: jax.Array, on_true: T, on_false: T) -> T:
    def select(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.where(condition, a, b)

    return jax.tree.map(select, on_true, on_false)


def _tree_scale[S](tree: S, scalar: jax.Array) -> S:
    def scale(x: jax.Array) -> jax.Array:
        return x * scalar

    return jax.tree.map(scale, tree)


def _tree_add[S](tree_a: S, tree_b: S) -> S:
    def add(a: jax.Array, b: jax.Array) -> jax.Array:
        return a + b

    return jax.tree.map(add, tree_a, tree_b)
