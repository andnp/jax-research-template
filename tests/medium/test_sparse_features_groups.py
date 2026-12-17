from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import pytest
from sparse_features.fta import FuzzyBoxes, FuzzyTiling, Membership
from sparse_features.fused import read_boxes, sgd_boxes

Read = Callable[[FuzzyBoxes, jax.Array, jax.Array, int], jax.Array]

UNITS = 16
BATCH = 24
BINS = 8
TILINGS = 3
GROUPS = (2, 4)
WIDTHS = (1, 3, 8, 16)
SEEDS = 4
STEP = jnp.float32(0.05)


def _boxes(membership: Membership, fuzziness: float) -> FuzzyBoxes:
    return FuzzyBoxes(FuzzyTiling(bins=BINS, tilings=TILINGS, fuzziness=fuzziness, membership=membership), members=2)


KERNEL = {
    f'{membership}-fuzziness{fuzziness:g}': _boxes(membership, fuzziness)
    for membership in ('cliff', 'ramp')
    for fuzziness in (1.0, 2.0)
}
JAX = {'hat-fuzziness2': _boxes('hat', 2.0)}
ALL = KERNEL | JAX


def _head(boxes: FuzzyBoxes, width: int, seed: int = 1):
    return jax.random.normal(jax.random.key(seed), (UNITS // 2 * TILINGS * boxes.cells, width))


def _units(seed: int = 0):
    return jnp.tanh(2.0 * jax.random.normal(jax.random.key(seed), (BATCH, UNITS)))


def _separate(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, groups: int):
    heads = jnp.split(head, groups)
    units = jnp.split(z, groups, axis=-1)
    return jnp.concatenate([read_boxes(boxes, h, u) for h, u in zip(heads, units, strict=True)], axis=-1)


def _separate_sgd(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array, groups: int):
    heads = jnp.split(head, groups)
    units = jnp.split(z, groups, axis=-1)
    grads = jnp.split(g, groups, axis=-1)
    updated = [sgd_boxes(boxes, h, u, gr, STEP) for h, u, gr in zip(heads, units, grads, strict=True)]
    return jnp.concatenate(updated, axis=0)


def _loss(read: Read, boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array):
    return (read(boxes, head, z, groups) ** 2).sum()


# Float32 sums over wide heads round at a scale set by the largest gradient, so atol follows it.
def _grads_match(got: jax.Array, want: jax.Array):
    return jnp.allclose(got, want, rtol=1e-4, atol=1e-3 + 1e-6 * jnp.abs(want).max())


class TestGroupedRead:
    @pytest.mark.parametrize("boxes", ALL.values(), ids=ALL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    @pytest.mark.parametrize("width", WIDTHS)
    def test_read_equals_separate_groups(self, boxes: FuzzyBoxes, groups: int, width: int):
        """Each group's columns of the grouped read equal that group's own read."""
        head, z = _head(boxes, width), _units()
        got = read_boxes(boxes, head, z, groups)
        assert got.shape == (BATCH, groups * width)
        assert jnp.allclose(got, _separate(boxes, head, z, groups), rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("boxes", KERNEL.values(), ids=KERNEL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    def test_read_under_jit(self, boxes: FuzzyBoxes, groups: int):
        """Jitted with the group count static, the grouped read still equals the separate reads."""
        head, z = _head(boxes, 3), _units()
        got = jax.jit(read_boxes, static_argnums=(0, 3))(boxes, head, z, groups)
        assert jnp.allclose(got, _separate(boxes, head, z, groups), rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("boxes", KERNEL.values(), ids=KERNEL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    def test_read_under_vmap(self, boxes: FuzzyBoxes, groups: int):
        """Each run of a vmapped batch, with its own head and units, reads as its separate groups."""
        heads = jnp.stack([_head(boxes, 3, seed) for seed in range(SEEDS)])
        zs = jnp.stack([_units(seed) for seed in range(SEEDS)])
        got = jax.vmap(partial(read_boxes, boxes, groups=groups))(heads, zs)
        want = jax.vmap(partial(_separate, boxes, groups=groups))(heads, zs)
        assert jnp.allclose(got, want, rtol=1e-5, atol=1e-5)


class TestGroupedGradient:
    @pytest.mark.parametrize("boxes", ALL.values(), ids=ALL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    @pytest.mark.parametrize("width", WIDTHS)
    def test_gradient_equals_separate_groups(self, boxes: FuzzyBoxes, groups: int, width: int):
        """The gradients wrt head and units of the grouped read equal those of the separate reads."""
        head, z = _head(boxes, width), _units()
        grads = jax.jit(jax.grad(partial(_loss, read_boxes, boxes, groups), argnums=(0, 1)))(head, z)
        expected = jax.grad(partial(_loss, _separate, boxes, groups), argnums=(0, 1))(head, z)
        for got, want in zip(grads, expected, strict=True):
            assert _grads_match(got, want)


class TestGroupedSgd:
    @pytest.mark.parametrize("boxes", ALL.values(), ids=ALL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    @pytest.mark.parametrize("width", WIDTHS)
    def test_update_equals_separate_groups(self, boxes: FuzzyBoxes, groups: int, width: int):
        """The grouped in-place update equals each group's update on its own row slice."""
        head, z = _head(boxes, width), _units()
        g = jax.random.normal(jax.random.key(2), (BATCH, groups * width))
        got = sgd_boxes(boxes, head, z, g, STEP, groups)
        assert got.shape == head.shape
        assert jnp.allclose(got, _separate_sgd(boxes, head, z, g, groups), rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("boxes", KERNEL.values(), ids=KERNEL.keys())
    @pytest.mark.parametrize("groups", GROUPS)
    def test_update_under_jit_and_vmap(self, boxes: FuzzyBoxes, groups: int):
        """Jitted and vmapped over runs, each run's grouped update equals its separate updates."""
        heads = jnp.stack([_head(boxes, 3, seed) for seed in range(SEEDS)])
        zs = jnp.stack([_units(seed) for seed in range(SEEDS)])
        gs = jnp.stack([jax.random.normal(jax.random.key(seed + 10), (BATCH, groups * 3)) for seed in range(SEEDS)])
        got = jax.jit(jax.vmap(partial(sgd_boxes, boxes, groups=groups), in_axes=(0, 0, 0, None)))(heads, zs, gs, STEP)
        want = jax.vmap(partial(_separate_sgd, boxes, groups=groups))(heads, zs, gs)
        assert jnp.allclose(got, want, rtol=1e-5, atol=1e-5)


class TestGroupValidation:
    def test_groups_must_divide_the_unit_pairs(self):
        """Three groups cannot split eight unit pairs, so both the read and the update refuse."""
        boxes = KERNEL['cliff-fuzziness1']
        head, z, g = _head(boxes, 3), _units(), jnp.zeros((BATCH, 9))
        with pytest.raises(ValueError, match='do not split into 3 groups'):
            read_boxes(boxes, head, z, 3)
        with pytest.raises(ValueError, match='do not split into 3 groups'):
            sgd_boxes(boxes, head, z, g, STEP, 3)
