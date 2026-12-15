"""Gathering a fuzzy tiling activation's active bins must reproduce the dense activation exactly."""

import jax
import jax.numpy as jnp
import pytest
from sparse_features.fta import FuzzyBoxes, FuzzyTiling

CODERS = [
    FuzzyTiling(bins=8),
    FuzzyTiling(bins=8, tilings=4),
    FuzzyTiling(bins=16, tilings=3, fuzziness=0.5),
    FuzzyTiling(bins=6, tilings=2, fuzziness=2.0),
]


def _inputs(coder: FuzzyTiling):
    """Random points in and beyond [-1, 1], plus points just either side of every bin edge, where the window is decided.

    Exactly on an edge, the definition's own rounding decides whether a bin a whole number of widths away is excited.
    """
    random = jax.random.uniform(jax.random.PRNGKey(0), (256,), minval=-1.3, maxval=1.3)
    edges = coder.lowers().ravel()
    return jnp.concatenate([random, edges - 1e-4, edges + 1e-4])


def _scatter(coder: FuzzyTiling, z: jax.Array):
    index, values = coder.active(z)
    dense = jnp.zeros((*z.shape, coder.tilings, coder.bins + 1))
    rows = jnp.arange(z.shape[0])[:, None, None]
    tilings = jnp.arange(coder.tilings)[None, :, None]
    return dense.at[rows, tilings, index].add(values)


@pytest.mark.parametrize('coder', CODERS, ids=str)
class TestGatherMatchesDense:
    def test_active_bins_reproduce_every_value(self, coder: FuzzyTiling):
        """Scattering the gathered window back gives the dense activation: no excited bin is outside the window."""
        z = _inputs(coder)

        assert jnp.allclose(_scatter(coder, z), coder.dense(z))

    def test_rows_lay_every_unit_out_in_one_table(self, coder: FuzzyTiling):
        """Scattering the flat rows of several units back gives each unit's dense activation, unit after unit."""
        z = _inputs(coder)
        units = jnp.stack([z, z[::-1], -z], axis=-1)
        rows, values = coder.rows(units)

        table = jnp.zeros((z.shape[0], 3 * coder.tilings * (coder.bins + 1))).at[jnp.arange(z.shape[0])[:, None], rows].add(values)

        assert jnp.allclose(table, coder.dense(units).reshape(z.shape[0], -1))

    def test_windows_lay_every_unit_out_in_one_table(self, coder: FuzzyTiling):
        """Scattering the windows of several units back gives each unit's dense activation, unit after unit."""
        z = _inputs(coder)
        units = jnp.stack([z, z[::-1], -z], axis=-1)
        first, values = coder.windows(units)
        cells = first[..., None] + jnp.arange(coder.window) + jnp.arange(first.shape[-1])[:, None] * (coder.bins + 1)

        table = jnp.zeros((z.shape[0], 3 * coder.tilings * (coder.bins + 1)))
        table = table.at[jnp.arange(z.shape[0])[:, None, None], cells].add(values)

        assert jnp.allclose(table, coder.dense(units).reshape(z.shape[0], -1))

    def test_window_reads_have_the_dense_gradient(self, coder: FuzzyTiling):
        """A weighted read of each tiling's window has the same value and gradient in z as the dense read."""
        z = _inputs(coder)[:, None]
        weights = jax.random.normal(jax.random.PRNGKey(1), (coder.tilings, coder.bins + 1))
        tilings = jnp.arange(coder.tilings)[:, None]

        def window_read(z: jax.Array):
            first, values = coder.windows(z)
            cells = first[..., None] + jnp.arange(coder.window)
            return (values * weights[tilings, cells]).sum()

        def dense_read(z: jax.Array):
            return (coder.dense(z) * weights).sum()

        assert jnp.allclose(window_read(z), dense_read(z), atol=1e-4)
        assert jnp.allclose(jax.grad(window_read)(z), jax.grad(dense_read)(z))

    def test_reading_weights_has_the_dense_gradient(self, coder: FuzzyTiling):
        """A weighted read of the active bins has the same value and gradient in z as the dense read."""
        z = _inputs(coder)
        weights = jax.random.normal(jax.random.PRNGKey(1), (coder.tilings, coder.bins + 1))
        tilings = jnp.arange(coder.tilings)[:, None]

        def sparse_read(z: jax.Array):
            index, values = coder.active(z)
            return (values * weights[tilings, index]).sum()

        def dense_read(z: jax.Array):
            return (coder.dense(z) * weights).sum()

        assert jnp.allclose(sparse_read(z), dense_read(z), atol=1e-4)
        assert jnp.allclose(jax.grad(sparse_read)(z), jax.grad(dense_read)(z))


class TestBinning:
    @pytest.mark.parametrize('coder', CODERS, ids=str)
    def test_every_tiling_holds_each_point_in_one_full_bin(self, coder: FuzzyTiling):
        """Each tiling covers [-1, 1]: every point between its edges sits inside exactly one bin of each tiling."""
        z = jax.random.uniform(jax.random.PRNGKey(2), (101,), minval=-1.0, maxval=1.0)

        full = coder.dense(z) == 1.0

        assert jnp.all(full.sum(axis=-1) == 1)

    def test_points_far_outside_the_range_excite_nothing(self):
        """Beyond every tiling's reach, there are no features to learn from."""
        coder = FuzzyTiling(bins=8, tilings=4)
        z = jnp.array([-3.0, 3.0])

        _, values = coder.active(z)

        assert jnp.all(values == 0.0)

    def test_tilings_offset_their_edges(self):
        """Offset tilings split [-1, 1] at different points, so two nearby points can share one tiling's bin but not another's."""
        coder = FuzzyTiling(bins=4, tilings=2)
        z = jnp.array([-0.6, -0.4])

        own = jnp.argmax(coder.dense(z) == 1.0, axis=-1)

        assert own[0, 0] != own[1, 0]
        assert own[0, 1] == own[1, 1]


class TestBoxes:
    @pytest.mark.parametrize('coder', CODERS, ids=str)
    def test_one_member_boxes_are_the_slab_rows(self, coder: FuzzyTiling):
        """A box of one member is the same cell as its slab, so members = 1 changes no feature."""
        z = _inputs(coder)
        units = jnp.stack([z, z[::-1], -z], axis=-1)

        box_rows, box_values = FuzzyBoxes(coder, members=1).rows(units)
        rows, values = coder.rows(units)

        assert jnp.array_equal(box_rows, rows)
        assert jnp.allclose(box_values, values)

    @pytest.mark.parametrize('units', [2, 4])
    @pytest.mark.parametrize('coder', CODERS, ids=str)
    def test_rows_lay_every_box_out_in_one_table(self, coder: FuzzyTiling, units: int):
        """Scattering the flat rows of every box back gives the dense product of its members, box after box."""
        z = _inputs(coder)
        points = jnp.stack([z, z[::-1], -z, 0.5 * z][:units], axis=-1)
        boxes = FuzzyBoxes(coder, members=2)
        rows, values = boxes.rows(points)

        table = jnp.zeros((z.shape[0], units // 2 * coder.tilings * boxes.cells))
        table = table.at[jnp.arange(z.shape[0])[:, None], rows].add(values)

        assert jnp.allclose(table, boxes.dense(points))

    def test_boxes_reject_units_that_do_not_split_into_tuples(self):
        """Units left over after grouping into tuples have no box, so they are an error."""
        boxes = FuzzyBoxes(FuzzyTiling(bins=8, tilings=2), members=2)

        with pytest.raises(ValueError):
            boxes.rows(jnp.zeros((5, 3)))

    @pytest.mark.parametrize('coder', CODERS, ids=str)
    def test_box_reads_have_the_dense_gradient(self, coder: FuzzyTiling):
        """A weighted read of each box's active cells has the same value and gradient in z as the dense read."""
        z = _inputs(coder)
        points = jnp.stack([z, z[::-1]], axis=-1)
        boxes = FuzzyBoxes(coder, members=2)
        weights = jax.random.normal(jax.random.PRNGKey(1), (boxes.dense(points).shape[-1],))

        def sparse_read(z: jax.Array):
            rows, values = boxes.rows(z)
            return (values * weights[rows]).sum()

        def dense_read(z: jax.Array):
            return (boxes.dense(z) * weights).sum()

        assert jnp.allclose(sparse_read(points), dense_read(points), atol=1e-4)
        assert jnp.allclose(jax.grad(sparse_read)(points), jax.grad(dense_read)(points), atol=1e-5)
