"""Tests for reusable Petersen-matrix continuity residuals."""

import jax.numpy as jnp
from process_control.conservation.continuity import continuity_residuals


def test_continuity_residuals_project_each_process_row():
    """
    Closed and open process rows project onto their conserved totals.
    """
    stoichiometry = jnp.array([[1.0, -1.0], [1.0, 0.0]])
    composition = jnp.array([[1.0], [1.0]])

    residuals = continuity_residuals(stoichiometry, composition)

    assert jnp.array_equal(residuals, jnp.array([[0.0], [1.0]]))
