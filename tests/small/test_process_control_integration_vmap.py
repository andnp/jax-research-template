import jax
import jax.numpy as jnp
from process_control.integration import GuardedSystem, StageResult, advance, full_jvp_diagonal, state_check
from process_control.integration_records import AdvanceStatus, IntegrationContext, check_result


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
