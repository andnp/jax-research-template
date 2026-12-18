import jax
import jax.numpy as jnp
import pytest
from process_control.conservation.balance import check_conservation


def test_conservation_passes_signed_transfers_and_reports_worst_interval() -> None:
    """Signed interval transfers produce zero residuals and identify the largest interval."""
    result = check_conservation(
        jnp.array([1.0, 2.0, 1.5]),
        {"inlet": jnp.array([1.0, 0.0]), "outlet": jnp.array([0.0, -0.5])},
        valid=jnp.array([True, True]),
        atol=1e-6,
    )

    assert jnp.allclose(result.residual, 0.0)
    assert result.passed.tolist() == [True, True]
    assert int(result.worst_index) == 0


def test_conservation_rejects_omitted_or_reversed_spill() -> None:
    """An omitted or reversed external spill fails the independent balance."""
    inventory = jnp.array([11.8, 12.0, 12.0])
    external = jnp.array([0.2, 0.2])

    omitted = check_conservation(inventory, {"net": external}, valid=jnp.ones(2, bool), atol=1e-6)
    accounted = check_conservation(
        inventory, {"net": external, "spill": jnp.array([0.0, -0.2])}, valid=jnp.ones(2, bool), atol=1e-6
    )
    reversed_spill = check_conservation(
        inventory, {"net": external, "spill": jnp.array([0.0, 0.2])}, valid=jnp.ones(2, bool), atol=1e-6
    )

    assert omitted.passed.tolist() == [True, False]
    assert accounted.passed.tolist() == [True, True]
    assert reversed_spill.passed.tolist() == [True, False]
    assert int(omitted.worst_index) == 1


def test_conservation_invalid_status_fails_zero_residual() -> None:
    """A held or invalid interval fails even if its inventory residual is zero."""
    result = check_conservation(
        jnp.array([1.0, 1.0]), {"transfer": jnp.array([0.0])}, valid=jnp.array([False]), atol=1e-6
    )

    assert result.passed.tolist() == [False]
    assert float(result.worst_abs_residual) == 0.0


def test_conservation_runs_under_jit() -> None:
    """The per-interval check remains JIT-compatible for fixed transfer names."""
    compiled = jax.jit(check_conservation, static_argnames=("atol",))
    result = compiled(
        jnp.array([0.0, 1.0, 3.0]),
        {"input": jnp.array([1.0, 2.0])},
        valid=jnp.array([True, True]),
        atol=1e-6,
    )

    assert result.passed.tolist() == [True, True]


@pytest.mark.parametrize("atol", [-1.0, float("inf"), float("nan")])
def test_conservation_rejects_invalid_tolerance(atol: float) -> None:
    """Invalid tolerances are rejected before a trace can be qualified."""
    with pytest.raises(ValueError, match="atol"):
        check_conservation(jnp.array([0.0, 1.0]), {"input": jnp.array([1.0])}, valid=jnp.array([True]), atol=atol)


def test_nonfinite_transfer_fails_at_the_affected_interval() -> None:
    """A missing transfer cannot pass the balance.

    The diagnostic should identify the affected interval even when other rows close.
    """
    result = check_conservation(
        jnp.ones(3), {"flow": jnp.array([0.0, jnp.nan])}, valid=jnp.ones(2, bool), atol=0.0
    )
    assert result.passed.tolist() == [True, False]
    assert int(result.worst_index) == 1
