import jax.numpy as jnp
from process_control.conservation.composition import totals


class TestCompositionTotals:
    def test_process_extents_project_to_cod_nitrogen_and_charge(self):
        """A Petersen-style process matrix preserves nitrogen and charge while COD may be consumed."""
        process_amounts = jnp.array([[-2.0, 1.0, 1.0], [0.0, -1.0, 1.0]])
        composition = jnp.array([[1.0, 1.0, -1.0], [0.0, 1.0, -1.0], [0.0, 1.0, -1.0]])

        result = totals(process_amounts, composition)

        assert jnp.allclose(result, jnp.array([[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

    def test_batched_stream_amounts_project_to_multiple_qualities(self):
        """Batched component amounts produce COD, nitrogen and TSS columns in one product."""
        amounts = jnp.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
        composition = jnp.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.75], [0.0, 1.0, 0.0]])

        result = totals(amounts, composition)

        assert result.shape == (2, 3)
        assert jnp.allclose(result, jnp.array([[5.0, 7.0, 2.25], [11.0, 13.0, 4.5]]))
