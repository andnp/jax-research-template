"""Gathering a fuzzy tiling activation's active bins must reproduce the dense activation exactly."""

import jax
import jax.numpy as jnp
import pytest
from sparse_features.fta import FuzzyBoxes, FuzzyTiling, Membership
from sparse_features.fused import read_boxes

CODERS = [
    FuzzyTiling(bins=8),
    FuzzyTiling(bins=8, tilings=4),
    FuzzyTiling(bins=16, tilings=3, fuzziness=0.5),
    FuzzyTiling(bins=6, tilings=2, fuzziness=2.0),
    FuzzyTiling(bins=8, tilings=3, fuzziness=2.0, membership='ramp'),
    FuzzyTiling(bins=8, tilings=2, fuzziness=0.5, membership='hat'),
    FuzzyTiling(bins=8, tilings=2, fuzziness=1.0, membership='hat'),
    FuzzyTiling(bins=6, tilings=2, fuzziness=0.0),
]
# A hat peaks at its bin's centre, so away from it no bin holds weight 1.
FULL_BIN_CODERS = [coder for coder in CODERS if coder.membership != 'hat']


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

        assert jnp.allclose(_scatter(coder, z), coder.dense(z), atol=1e-5)

    def test_rows_lay_every_unit_out_in_one_table(self, coder: FuzzyTiling):
        """Scattering the flat rows of several units back gives each unit's dense activation, unit after unit."""
        z = _inputs(coder)
        units = jnp.stack([z, z[::-1], -z], axis=-1)
        rows, values = coder.rows(units)

        table = jnp.zeros((z.shape[0], 3 * coder.tilings * (coder.bins + 1))).at[jnp.arange(z.shape[0])[:, None], rows].add(values)

        assert jnp.allclose(table, coder.dense(units).reshape(z.shape[0], -1), atol=1e-5)

    def test_windows_lay_every_unit_out_in_one_table(self, coder: FuzzyTiling):
        """Scattering the windows of several units back gives each unit's dense activation, unit after unit."""
        z = _inputs(coder)
        units = jnp.stack([z, z[::-1], -z], axis=-1)
        first, values = coder.windows(units)
        cells = first[..., None] + jnp.arange(coder.window) + jnp.arange(first.shape[-1])[:, None] * (coder.bins + 1)

        table = jnp.zeros((z.shape[0], 3 * coder.tilings * (coder.bins + 1)))
        table = table.at[jnp.arange(z.shape[0])[:, None, None], cells].add(values)

        assert jnp.allclose(table, coder.dense(units).reshape(z.shape[0], -1), atol=1e-5)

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
    @pytest.mark.parametrize('coder', FULL_BIN_CODERS, ids=str)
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

        assert jnp.allclose(table, boxes.dense(points), atol=1e-5)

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


class TestMembershipShapes:
    def test_ramp_gives_own_bin_full_weight_and_falls_off_linearly(self):
        """A ramp weighs a neighbour at distance d as 1 - d / eta, and nothing beyond eta."""
        coder = FuzzyTiling(bins=8, fuzziness=2.0, membership='ramp')

        values = coder.dense(jnp.array([-0.125]))[0, 0]

        assert jnp.allclose(values, jnp.array([0.0, 0.25, 0.75, 1.0, 0.75, 0.25, 0.0, 0.0, 0.0]))

    def test_ramp_memberships_are_continuous_across_bin_edges(self):
        """Just either side of any bin edge, every ramp weight agrees, so the features change smoothly with z."""
        coder = FuzzyTiling(bins=8, tilings=2, fuzziness=2.0, membership='ramp')
        edges = coder.lowers().ravel()

        assert jnp.allclose(coder.dense(edges - 1e-4), coder.dense(edges + 1e-4), atol=1e-3)

    def test_half_fuzzy_hat_is_a_tent_inside_its_own_bin(self):
        """A hat with fuzziness 0.5 weighs its bin 1 at the centre and near 0 at both edges, so z excites one bin per tiling."""
        coder = FuzzyTiling(bins=8, tilings=2, fuzziness=0.5, membership='hat')
        z = jax.random.uniform(jax.random.PRNGKey(7), (201,), minval=-1.0, maxval=1.0)
        lowers = coder.lowers()[0, :-1]

        centre = jnp.diagonal(coder.dense(lowers + coder.delta / 2)[:, 0, :-1])
        left_edge = jnp.diagonal(coder.dense(lowers + 1e-4)[:, 0, :-1])
        right_edge = jnp.diagonal(coder.dense(lowers + coder.delta - 1e-4)[:, 0, :-1])

        assert jnp.all((coder.dense(z) > 0).sum(axis=-1) == 1)
        assert jnp.allclose(centre, 1.0, atol=1e-5)
        assert jnp.all(left_edge < 1e-2) and jnp.all(right_edge < 1e-2)

    @pytest.mark.parametrize(
        ('membership', 'fuzziness', 'window'),
        [('hat', 0.5, 1), ('hat', 1.0, 3), ('cliff', 1.0, 3), ('ramp', 1.0, 3)],
    )
    def test_window_gathers_only_the_bins_a_membership_can_reach(self, membership: Membership, fuzziness: float, window: int):
        """A hat's distance is from bin centres, so only its own bin can be nonzero at fuzziness 0.5; the other shapes reach a bin each side."""
        assert FuzzyTiling(bins=8, fuzziness=fuzziness, membership=membership).window == window

    def test_full_fuzzy_hat_interpolates_between_neighbouring_centres(self):
        """A hat with fuzziness 1 is linear interpolation: at most two bins per tiling, and their weights sum to 1."""
        coder = FuzzyTiling(bins=8, tilings=2, fuzziness=1.0, membership='hat')
        z = jax.random.uniform(jax.random.PRNGKey(8), (101,), minval=-0.75, maxval=0.75)

        dense = coder.dense(z)

        assert jnp.all((dense > 0).sum(axis=-1) <= 2)
        assert jnp.allclose(dense.sum(axis=-1), 1.0, atol=1e-5)

    @pytest.mark.parametrize('fuzziness', [0.5, 1.0])
    def test_hat_memberships_are_continuous_across_bin_edges(self, fuzziness: float):
        """Just either side of any bin edge, every hat weight agrees, so the features change smoothly with z."""
        coder = FuzzyTiling(bins=8, tilings=2, fuzziness=fuzziness, membership='hat')
        edges = coder.lowers().ravel()

        assert jnp.allclose(coder.dense(edges - 1e-4), coder.dense(edges + 1e-4), atol=1e-3)

    def test_cliff_memberships_jump_at_the_fuzz_edge_and_ramp_memberships_do_not(self):
        """Bin 4 is at distance eta = 0.5 from z = 0.75: the cliff drops from about 0.5 to 0 there, the ramp stays at 0."""
        z = jnp.array([0.75 - 1e-4, 0.75 + 1e-4])
        cliff = FuzzyTiling(bins=8, fuzziness=2.0)
        ramp = FuzzyTiling(bins=8, fuzziness=2.0, membership='ramp')

        assert jnp.allclose(cliff.dense(z)[:, 0, 4], jnp.array([0.5, 0.0]), atol=1e-3)
        assert jnp.allclose(ramp.dense(z)[:, 0, 4], 0.0, atol=1e-3)

    def test_crisp_tiling_activates_only_the_bin_holding_z(self):
        """With fuzziness 0 each tiling gives exactly one bin of weight 1 per point, and every other bin 0."""
        coder = FuzzyTiling(bins=8, tilings=3, fuzziness=0.0)
        z = jax.random.uniform(jax.random.PRNGKey(3), (101,), minval=-1.0, maxval=1.0)

        dense = coder.dense(z)

        assert jnp.all(jnp.isin(dense, jnp.array([0.0, 1.0])))
        assert jnp.all(jnp.sum(dense, axis=-1) == 1.0)

    def test_crisp_boxes_read_one_cell_per_group_and_tiling(self):
        """Each crisp member activates one bin, so every group and tiling contributes one cell of weight 1."""
        coder = FuzzyTiling(bins=8, tilings=2, fuzziness=0.0)
        boxes = FuzzyBoxes(coder, members=2)
        z = jax.random.uniform(jax.random.PRNGKey(4), (101, 4), minval=-1.0, maxval=1.0)

        _, values = boxes.rows(z)

        assert values.shape == (101, 2 * coder.tilings)
        assert jnp.all(values == 1.0)

    @pytest.mark.parametrize(
        'coder',
        [
            FuzzyTiling(bins=8, tilings=2, fuzziness=2.0, membership='ramp'),
            FuzzyTiling(bins=8, tilings=2, fuzziness=0.0),
        ],
        ids=str,
    )
    def test_fused_read_matches_the_gathered_einsum(self, coder: FuzzyTiling):
        """Shapes the cliff kernel cannot compute must be read from their rows, not by the kernel."""
        boxes = FuzzyBoxes(coder, members=2)
        z = jax.random.uniform(jax.random.PRNGKey(5), (32, 4), minval=-1.0, maxval=1.0)
        head = jax.random.normal(jax.random.PRNGKey(6), (2 * coder.tilings * boxes.cells, 3))
        rows, values = boxes.rows(z)

        expected = jnp.einsum('...f,...fa->...a', values, head[rows])

        assert jnp.allclose(read_boxes(boxes, head, z), expected, atol=1e-5)
