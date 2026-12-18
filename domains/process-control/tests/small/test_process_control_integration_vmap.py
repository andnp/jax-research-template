from collections.abc import Mapping

import jax
import jax.numpy as jnp
from process_control.event_registry import compile_registry
from process_control.events import CrossingDirection, EventSpec, EventTolerance
from process_control.fields import LocalField
from process_control.integration import GuardedSystem, StageResult, advance, full_jvp_diagonal, state_check
from process_control.integration_policy import IntegrationPolicy, finite_only_policy
from process_control.integration_records import AdvanceStatus, IntegrationContext, check_result, nonfinite_check


def _rotating_system() -> GuardedSystem[jax.Array]:
    def check(state: jax.Array, _: IntegrationContext):
        return state_check(check_result((jnp.linalg.norm(state[:2]) > 1.1,)), (False,))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        x, y, rate = state
        derivative = jnp.array((-rate * y, rate * x, 0.0))
        return StageResult(derivative, {}, check(state, context))

    return GuardedSystem(stage=stage, check=check, project=lambda state: state, diagonal=full_jvp_diagonal(stage))


def test_vmapped_advance_matches_unbatched_lanes_with_mixed_retries() -> None:
    """A stiff lane retries while neighboring lanes retain their ordinary RK4 result.

    Nested JIT and vmap preserve the per-lane results and retry counts.
    """
    system = _rotating_system()
    context = IntegrationContext({})
    states = jnp.array(((1.0, 0.0, 3.0), (1.0, 0.0, 0.1), (1.0, 0.0, 0.1)))

    def one(state: jax.Array):
        return advance(system, state, context, 1.0, substeps=1)

    def stack_leaves(*leaves: jax.Array) -> jax.Array:
        return jnp.stack(leaves)

    expected = jax.tree.map(stack_leaves, *(one(state) for state in states))
    batched = jax.jit(jax.vmap(one))(states)
    nested = jax.jit(jax.vmap(jax.vmap(one)))(jnp.stack((states, states)))

    assert jnp.array_equal(batched.state, expected.state)
    assert jnp.array_equal(nested.state[0], expected.state)
    assert batched.status.tolist() == [AdvanceStatus.SUCCESS] * 3
    assert batched.checks.retries[0] > 0
    assert batched.checks.retries[1:].tolist() == [0, 0]


def test_capture_substeps_keeps_the_final_advance_bitwise_equal() -> None:
    """Capture each post-projection state without changing the final advance.

    The captured and ordinary paths agree bit for bit.
    """
    system = _rotating_system()
    state = jnp.asarray((1.0, 0.0, 0.1))
    context = IntegrationContext({})

    ordinary = advance(system, state, context, 1.0, substeps=4)
    captured = advance(system, state, context, 1.0, substeps=4, capture_substeps=True)

    assert ordinary.substep_states is None
    assert ordinary.substep_contexts is None
    assert ordinary.substep_quadratures is None
    assert captured.substep_states is not None
    assert captured.substep_contexts is not None
    assert captured.substep_quadratures is not None
    assert captured.substep_states.shape == (4, 3)
    assert jnp.array_equal(captured.state, ordinary.state)
    assert jnp.array_equal(captured.substep_states[-1], captured.state)
    assert captured.substep_contexts.modes == {}
    assert captured.substep_quadratures == {}


def test_located_event_transitions_before_the_next_substep() -> None:
    """A located crossing changes mode before the next substep, including inside a mixed batch.

    A lane without a crossing keeps its state and mode while the other lane transitions.
    """
    def surface(
        state: jax.Array,
        _params: object,
        _modes: Mapping[str, jax.Array],
        _inputs: Mapping[str, jax.Array],
        _fields: Mapping[LocalField, jax.Array],
    ) -> jax.Array:
        return state

    def active(modes: Mapping[str, jax.Array]) -> jax.Array:
        return modes["active"] == 0

    def transition(_modes: Mapping[str, jax.Array]) -> Mapping[str, jax.Array]:
        return {"active": jnp.array(1, dtype=jnp.int32)}

    event = EventSpec(
        "trip",
        surface,
        "state",
        CrossingDirection.DOWN,
        active,
        EventTolerance(time_h=1e-4, surface=1e-4),
        transition,
        ("active",),
    )
    policy = IntegrationPolicy((), finite_only_policy().check_domain_state, modes={"active": "active"}, events=(event,))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        direction = jnp.where(context.modes["unit.active"] == 0, -1.0, 1.0)
        return StageResult(jnp.asarray(direction), {}, state_check(check_result(()), ()))

    def check(_state: jax.Array, _context: IntegrationContext):
        return state_check(check_result(()), ())

    def project(state: jax.Array) -> jax.Array:
        return state

    def diagonal(_state: jax.Array, _context: IntegrationContext) -> jax.Array:
        return jnp.zeros((1,))

    def surfaces(state: jax.Array, _context: IntegrationContext) -> jax.Array:
        return jnp.asarray([state])

    system = GuardedSystem(
        stage=stage,
        check=check,
        project=project,
        diagonal=diagonal,
        registry=compile_registry({"unit": policy}),
        surfaces=surfaces,
    )

    def run(state: jax.Array):
        return advance(
            system,
            state,
            IntegrationContext({"unit.active": jnp.asarray(0, jnp.int32)}),
            2.0,
            substeps=2,
            integrator="euler",
        )

    result = jax.jit(run)(jnp.asarray(0.5))

    assert jnp.isclose(result.state, 1.5, atol=1e-4)
    assert int(result.context.modes["unit.active"]) == 1
    assert int(result.checks.transitions) == 1
    assert int(result.status) == AdvanceStatus.SUCCESS

    batched = jax.jit(jax.vmap(run))(jnp.asarray([0.5, 4.0]))

    assert jnp.allclose(batched.state, jnp.asarray([1.5, 2.0]), atol=1e-4)
    assert batched.context.modes["unit.active"].tolist() == [1, 0]
    assert batched.checks.transitions.tolist() == [1, 0]
    assert batched.status.tolist() == [AdvanceStatus.SUCCESS, AdvanceStatus.SUCCESS]


def test_domain_guard_retries_a_negative_rk_stage_without_sanitizing() -> None:
    """B3 keeps the domain barrier when an RK4 stage crosses x >= 0.

    The trial must be retried and complete near the five-retry guarded result.
    """
    context = IntegrationContext({})

    def check(state: jax.Array, _context: IntegrationContext):
        return state_check(check_result((state < 0.0,)), (False,))

    def stage(state: jax.Array, current: IntegrationContext) -> StageResult[jax.Array]:
        return StageResult(-4.0 * state, {}, check(state, current))

    system = GuardedSystem(
        stage=stage,
        check=check,
        project=lambda state: state,
        diagonal=full_jvp_diagonal(stage),
    )
    result = advance(system, jnp.asarray(1.0), context, 1.0, substeps=1)

    assert int(result.status) == AdvanceStatus.SUCCESS
    assert jnp.isclose(result.state, 0.020221982, atol=1e-7)
    assert int(result.checks.retries) == 5
    assert float(result.completed_time_h) == 1.0


def test_nonfinite_rk_stage_derivative_is_rejected_at_endpoint() -> None:
    """Without a per-stage finite-RHS flag, the non-finite trial endpoint still rejects the advance.

    Its reported reason comes from the whole-state endpoint check.
    """
    context = IntegrationContext({})

    def check(state: jax.Array, _context: IntegrationContext):
        return state_check(nonfinite_check({"state": state}), (False,))

    def stage(_state: jax.Array, _context: IntegrationContext) -> StageResult[jax.Array]:
        return StageResult(jnp.asarray(jnp.nan), {}, state_check(check_result(()), ()))

    system = GuardedSystem(
        stage=stage,
        check=check,
        project=lambda state: state,
        diagonal=full_jvp_diagonal(stage),
    )
    result = advance(system, jnp.asarray(1.0), context, 1.0, substeps=1)

    assert int(result.status) == AdvanceStatus.RETRY_EXHAUSTED
    assert int(result.checks.reason) == 1
    assert bool(jnp.isfinite(result.state))
    assert float(result.completed_time_h) == 0.0
    assert int(result.checks.retries) > 0


def test_scheduled_event_ties_with_a_located_event() -> None:
    """A timed ramp boundary and a physical crossing at the same instant both transition."""
    def event(name: str, mode: str) -> EventSpec[jax.Array, None]:
        return EventSpec(
            name,
            lambda state, _params, _modes, _inputs, _fields: state - 0.5,
            "state",
            CrossingDirection.UP,
            lambda modes: modes[mode] == 0,
            EventTolerance(1e-6, 1e-6),
            lambda _modes: {mode: jnp.asarray(1, jnp.int32)},
            (mode,),
        )

    policy = IntegrationPolicy(
        (),
        finite_only_policy().check_domain_state,
        modes={"scheduled": "scheduled", "physical": "physical"},
        events=(event("scheduled", "scheduled"), event("physical", "physical")),
    )

    def stage(state: jax.Array, _context: IntegrationContext) -> StageResult[jax.Array]:
        return StageResult(jnp.asarray(1.0), {}, state_check(check_result(()), ()))

    system = GuardedSystem(
        stage=stage,
        check=lambda _state, _context: state_check(check_result(()), ()),
        project=lambda state: state,
        diagonal=lambda _state, _context: jnp.zeros((1,)),
        registry=compile_registry({"unit": policy}),
        surfaces=lambda state, _context: jnp.asarray([jnp.inf, state - 0.5]),
        event_times=lambda _state, _context: jnp.asarray([0.5, jnp.inf]),
    )

    result = advance(
        system,
        jnp.asarray(0.0),
        IntegrationContext({"unit.scheduled": jnp.asarray(0, jnp.int32), "unit.physical": jnp.asarray(0, jnp.int32)}),
        1.0,
        substeps=1,
        integrator="euler",
    )

    assert int(result.status) == AdvanceStatus.SUCCESS
    assert result.context.modes == {"unit.scheduled": 1, "unit.physical": 1}
    assert int(result.checks.transitions) == 2
