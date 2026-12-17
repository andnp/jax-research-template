"""Tests for reusable Petersen-matrix continuity residuals."""

import jax
import jax.numpy as jnp
import pytest
from process_control.conservation.continuity import continuity_residuals, inventory_residual


def test_continuity_residuals_project_each_process_row():
    """
    Closed and open process rows project onto their conserved totals.
    """
    stoichiometry = jnp.array([[1.0, -1.0], [1.0, 0.0]])
    composition = jnp.array([[1.0], [1.0]])

    residuals = continuity_residuals(stoichiometry, composition)

    assert jnp.array_equal(residuals, jnp.array([[0.0], [1.0]]))


def test_inventory_residual_jit_handles_batched_signed_transfers():
    """
    JIT evaluation preserves positive-inlet and negative-outlet signs.
    """
    residual = jax.jit(inventory_residual)(
        jnp.array([1.0, 2.0]),
        jnp.array([4.0, 1.5]),
        inlet=jnp.array([5.0, 2.0]),
        outlet=jnp.array([-2.0, -3.0]),
    )
    assert jnp.array_equal(residual, jnp.array([0.0, 0.5]))


def test_inventory_residual_supports_closed_scalar_inventory():
    """
    A closed inventory has no transfer terms and a direct delta residual.
    """
    assert inventory_residual(jnp.asarray(2.0), jnp.asarray(5.0)) == 3.0


def test_inventory_residual_rejects_shape_mismatches():
    """
    Mismatched state or transfer shapes cannot broadcast silently.
    """
    with pytest.raises(ValueError, match="after shape"):
        inventory_residual(jnp.ones(2), jnp.ones(3))
    with pytest.raises(ValueError, match="transfer 'inlet' shape"):
        inventory_residual(jnp.ones(2), jnp.ones(2), inlet=jnp.asarray(1.0))
