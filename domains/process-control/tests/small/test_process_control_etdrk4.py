from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.integration import GuardedSystem, StageResult, StateCheck, advance, full_jvp_diagonal
from process_control.integration_records import IntegrationContext


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _system(rate: Callable[[jax.Array], jax.Array]) -> GuardedSystem[jax.Array]:
    valid = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        del context
        return StageResult(rate(state), {}, valid)

    return GuardedSystem(stage, lambda state, context: valid, lambda state: state, full_jvp_diagonal(stage, (0, 1)))


def test_etdrk4_is_exact_for_a_linear_diagonal_system() -> None:
    """A diagonal linear RHS is absorbed exactly by ETDRK4.

    This protects the exponential coefficient path from drift.
    """
    rate = jnp.asarray((-2.0, -7.0))
    initial = jnp.asarray((1.0, -0.3))
    result = advance(
        _system(lambda state: rate * state),
        initial,
        IntegrationContext({}),
        0.5,
        substeps=3,
        integrator="etdrk4",
    )

    assert jnp.allclose(result.state, initial * jnp.exp(0.5 * rate), rtol=1e-13, atol=1e-13)


def test_etdrk4_zero_diagonal_quadrature_reduces_to_rk4() -> None:
    """A zero-diagonal, linearly changing ledger rate uses classical RK4 weights."""
    valid = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        del context
        return StageResult(jnp.ones_like(state), {"inventory": {"amount": state[0]}}, valid)

    system = GuardedSystem(stage, lambda state, context: valid, lambda state: state, full_jvp_diagonal(stage, (0,)))
    result = advance(system, jnp.asarray((0.0,)), IntegrationContext({}), 0.4, 1, integrator="etdrk4")

    assert jnp.allclose(result.quadratures["inventory"]["amount"], 0.5 * 0.4**2, rtol=1e-13, atol=1e-13)


def test_etdrk4_ledger_matches_an_exponentially_decaying_inventory() -> None:
    """Close an inventory ledger against the exact ETD state change in one stiff step."""
    valid = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        del context
        return StageResult(
            -10.0 * state,
            {"inventory": {"removed": 10.0 * state}},
            valid,
        )

    system = GuardedSystem(stage, lambda state, context: valid, lambda state: state, full_jvp_diagonal(stage, (0,)))
    initial = jnp.asarray((1.0,))
    result = advance(system, initial, IntegrationContext({}), 1.0, 1, integrator="etdrk4")

    assert jnp.allclose(result.state[0], jnp.exp(-10.0), rtol=1e-13, atol=1e-13)
    assert jnp.allclose(result.quadratures["inventory"]["removed"], initial[0] - result.state[0], rtol=1e-13, atol=1e-13)


def test_etdrk4_converges_at_fourth_order_on_a_stiff_nonlinear_ode() -> None:
    """A coupled stiff nonlinear ODE converges at fourth order.

    A fine RK4 trajectory supplies the independent reference.
    """
    def rate(state: jax.Array) -> jax.Array:
        return jnp.asarray((-60.0 * state[0] + 8.0 * state[0] * state[1], -2.0 * state[1] + 0.2 * state[0] ** 2))

    system = _system(rate)
    initial = jnp.asarray((0.4, 0.8))
    context = IntegrationContext({})
    reference = advance(system, initial, context, 0.2, substeps=8192).state
    errors = jnp.stack(
        [
            jnp.linalg.norm(advance(system, initial, context, 0.2, substeps=steps, integrator="etdrk4").state - reference)
            for steps in (8, 16, 32)
        ]
    )
    slopes = jnp.log(errors[:-1] / errors[1:]) / jnp.log(2.0)

    assert jnp.all((slopes > 3.5) & (slopes < 4.5))


def test_vmapped_etdrk4_matches_independent_advances() -> None:
    """Colored JVP refresh under vmap matches scalar advances.

    The parity check uses x64 precision to expose batching differences.
    """
    rates = jnp.asarray((-2.0, -7.0))
    system = _system(lambda state: rates * state)
    context = IntegrationContext({})
    states = jnp.asarray(((1.0, 0.2), (0.3, 1.4), (0.8, -0.6)))

    def one(state: jax.Array):
        return advance(system, state, context, 0.4, substeps=5, integrator="etdrk4")

    expected = jnp.stack([one(state).state for state in states])
    batched = jax.jit(jax.vmap(one))(states)

    assert jnp.allclose(batched.state, expected, rtol=1e-12, atol=1e-12)
