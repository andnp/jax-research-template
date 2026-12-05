"""Convergence and stability contracts for the standalone ROS2 trial kernel."""

from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import pytest
from process_control.integration import (
    GuardedSystem,
    Linearization,
    StageResult,
    StateCheck,
    linearize,
    rk4_trial,
    ros2_trial,
)
from process_control.integration_records import IntegrationContext


@pytest.fixture(scope="module", autouse=True)
def float64() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _valid_system(rate: Callable[[jax.Array], jax.Array]) -> GuardedSystem[jax.Array]:
    valid = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))

    def stage(state: jax.Array, context: IntegrationContext) -> StageResult[jax.Array]:
        del context
        return StageResult(rate(state), {}, valid)

    def check(state: jax.Array, context: IntegrationContext) -> StateCheck:
        del state, context
        return valid

    return GuardedSystem(stage, check, lambda state: state)


def _linearization_from_jacobian(jacobian: jax.Array, h: jax.Array) -> Linearization:
    gamma = jnp.asarray(1.0 + 1.0 / jnp.sqrt(2.0), dtype=jacobian.dtype)
    matrix = jnp.eye(jacobian.shape[0], dtype=jacobian.dtype) - gamma * h * jacobian
    lu, pivots = jsp_linalg.lu_factor(matrix)
    return Linearization(lu, pivots)


def _nonlinear_endpoint(initial: jax.Array, steps: int, perturbed: bool) -> jax.Array:
    context = IntegrationContext({})

    def rate(state: jax.Array) -> jax.Array:
        return jnp.array((-state[0] ** 2, -2.0 * state[1] ** 2))

    system = _valid_system(rate)
    h = jnp.asarray(0.2 / steps, dtype=initial.dtype)
    perturbation = jnp.asarray(((0.2, 0.1), (-0.15, 0.25)), dtype=initial.dtype)

    def run(state: jax.Array) -> jax.Array:
        def step(current: jax.Array, _: None) -> tuple[jax.Array, None]:
            if perturbed:
                jacobian = jax.jacfwd(rate)(current) + perturbation
                factor = _linearization_from_jacobian(jacobian, h)
            else:
                factor = linearize(system, current, context, h)
            trial = ros2_trial(system, current, context, h, factor)
            return trial.state, None

        endpoint, _ = jax.lax.scan(step, state, xs=None, length=steps)
        return endpoint

    return jax.jit(run)(initial)


def _convergence_slopes(perturbed: bool) -> jax.Array:
    initial = jnp.asarray((1.0, 0.5), dtype=jnp.float64)
    exact = jnp.asarray((1.0 / 1.2, 0.5 / 1.2), dtype=jnp.float64)
    errors = jnp.stack([jnp.linalg.norm(_nonlinear_endpoint(initial, steps, perturbed) - exact) for steps in (10, 20, 40)])
    return jnp.log(errors[:-1] / errors[1:]) / jnp.log(2.0)


def test_ros2_has_second_order_convergence_with_exact_jacobian():
    """A smooth two-state nonlinear ODE converges at second order over three decreasing step sizes."""
    slopes = _convergence_slopes(perturbed=False)

    assert jnp.all((slopes > 1.9) & (slopes < 2.1))


def test_ros2_w_property_preserves_order_with_perturbed_jacobian():
    """Perturbing the Jacobian approximation leaves the nonlinear ROS2 convergence order at two."""
    slopes = _convergence_slopes(perturbed=True)

    assert jnp.all((slopes > 1.9) & (slopes < 2.1))


def test_ros2_remains_bounded_where_rk4_diverges():
    """For eigenvalues −10⁴ and −1, ROS2 stays close to the exact 0.1 h solution while one RK4 step diverges."""
    context = IntegrationContext({})

    def rate(state: jax.Array) -> jax.Array:
        return jnp.asarray((-1e4 * state[0], -state[1]))

    system = _valid_system(rate)
    initial = jnp.ones((2,), dtype=jnp.float64)
    h = jnp.asarray(1e-3, dtype=jnp.float64)
    factor = linearize(system, initial, context, h)

    def step(state: jax.Array, _: None) -> tuple[jax.Array, None]:
        return ros2_trial(system, state, context, h, factor).state, None

    def advance(state: jax.Array) -> tuple[jax.Array, None]:
        return jax.lax.scan(step, state, xs=None, length=100)

    endpoint, _ = jax.jit(advance)(initial)
    explicit = rk4_trial(system, initial, context, h).state
    exact = jnp.asarray((0.0, jnp.exp(-0.1)), dtype=jnp.float64)

    assert jnp.all(jnp.isfinite(endpoint))
    assert jnp.max(jnp.abs(endpoint)) < 1.1
    assert jnp.allclose(endpoint, exact, atol=1e-2, rtol=1e-2)
    assert jnp.abs(explicit[0]) > 1.0


def test_ros2_trapezoid_ledger_is_exact_for_linear_state():
    """A unit-slope state produces the exact trapezoid integral of its linearly changing ledger rate."""
    context = IntegrationContext({})
    valid = StateCheck(jnp.asarray(False), jnp.asarray(False), jnp.asarray(0, jnp.int32))

    def stage(state: jax.Array, _: IntegrationContext) -> StageResult[jax.Array]:
        return StageResult(jnp.ones_like(state), {"inventory": {"amount": state}}, valid)

    system = GuardedSystem(stage, lambda state, context: valid, lambda state: state)
    initial = jnp.asarray(0.0, dtype=jnp.float64)
    h = jnp.asarray(0.4, dtype=jnp.float64)
    factor = linearize(system, initial, context, h)

    def run(state: jax.Array):
        return ros2_trial(system, state, context, h, factor)

    trial = jax.jit(run)(initial)

    assert jnp.allclose(trial.increments["inventory"]["amount"], 0.5 * h**2, atol=1e-14)
