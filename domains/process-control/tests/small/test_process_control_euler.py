from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import pytest
from process_control.integration import GuardedSystem, StageResult, StateCheck, advance
from process_control.integration_records import IntegrationContext

VALID = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _system(rate: Callable[[jax.Array], jax.Array], ledger: Callable[[jax.Array], jax.Array] | None = None) -> GuardedSystem[jax.Array]:
    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        del context
        rates = {} if ledger is None else {"inventory": {"amount": ledger(state)}}
        return StageResult(rate(state), rates, VALID)

    def check(state: jax.Array, context: IntegrationContext) -> StateCheck:
        del state, context
        return VALID

    def project(state: jax.Array) -> jax.Array:
        return state

    def diagonal(state: jax.Array, context: IntegrationContext) -> jax.Array:
        del context
        return jnp.zeros_like(state)

    return GuardedSystem(stage, check, project, diagonal)


def test_euler_takes_one_forward_step_per_substep() -> None:
    """Linear decay advances by the forward-Euler factor (1 - k h) once per substep, not by exp(-k h)."""
    result = advance(_system(lambda state: -2.0 * state), jnp.asarray(1.0), IntegrationContext({}), 0.5, substeps=4, integrator="euler")

    assert jnp.allclose(result.state, (1.0 - 2.0 * 0.125) ** 4, rtol=1e-14)


def test_euler_error_halves_with_the_step() -> None:
    """The global error is first order: doubling the substeps halves it."""
    exact = jnp.exp(-1.0)

    def error(substeps: int) -> float:
        result = advance(_system(lambda state: -state), jnp.asarray(1.0), IntegrationContext({}), 1.0, substeps=substeps, integrator="euler")
        return float(jnp.abs(result.state - exact))

    assert error(400) / error(800) == pytest.approx(2.0, rel=1e-2)


def test_euler_integrates_ledger_rates_at_the_segment_start() -> None:
    """A ledger rate is taken at each substep's start and multiplied by its duration, like the state update."""
    result = advance(
        _system(lambda state: jnp.ones_like(state), ledger=lambda state: state),
        jnp.asarray(0.0),
        IntegrationContext({}),
        0.4,
        substeps=2,
        integrator="euler",
    )

    assert jnp.allclose(result.quadratures["inventory"]["amount"], 0.0 * 0.2 + 0.2 * 0.2, rtol=1e-14)
