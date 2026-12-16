"""The fused SGD path must match a dense vjp update, in value and under jit, vmap and scan."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import pytest
from sparse_features.fta import FuzzyBoxes, FuzzyTiling, Membership
from sparse_features.fused import read_boxes, read_for_sgd, sgd_boxes

Read = Callable[[FuzzyBoxes, jax.Array, jax.Array], jax.Array]

MEMBERSHIPS: list[Membership] = ["cliff", "ramp"]
WIDTHS = (3, 8, 64)
FUZZINESS = (1.0, 2.0)
CASES = [(membership, width, fuzziness) for membership in MEMBERSHIPS for width in WIDTHS for fuzziness in FUZZINESS]
UNITS = 16
BATCH = 32
SEEDS = 5
STEPS = 10
STEP = jnp.float32(0.05)


def _boxes(membership: Membership, fuzziness: float) -> FuzzyBoxes:
    return FuzzyBoxes(FuzzyTiling(bins=16, tilings=4, fuzziness=fuzziness, membership=membership), members=2)


def _head(boxes: FuzzyBoxes, width: int, seed: int = 1):
    tables = UNITS // boxes.members * boxes.tiling.tilings
    return jax.random.normal(jax.random.key(seed), (tables * boxes.cells, width))


def _units(seed: int = 0):
    return jnp.tanh(2.0 * jax.random.normal(jax.random.key(seed), (BATCH, UNITS)))


def _gradient(width: int, seed: int = 2):
    return jax.random.normal(jax.random.key(seed), (BATCH, width))


def _reference(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    rows, values = boxes.rows(z)
    return jnp.einsum("...f,...fa->...a", values, head[rows])


def _dense_step(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array, step: jax.Array):
    dhead = jax.vjp(partial(_reference, boxes), head, z)[1](g)[0]
    return head - step * dhead


def _loss(read: Read, boxes: FuzzyBoxes, g: jax.Array, head: jax.Array, z: jax.Array):
    return (read(boxes, head, z) * g).sum()


def _z_gradient(read: Read, boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array):
    return jax.grad(_loss, argnums=4)(read, boxes, g, head, z)


def _fused_scan_step(boxes: FuzzyBoxes, step: jax.Array, z: jax.Array, head: jax.Array, _):
    q = read_for_sgd(boxes, head, z)
    return sgd_boxes(boxes, head, z, q, step), None


def _dense_scan_step(boxes: FuzzyBoxes, step: jax.Array, z: jax.Array, head: jax.Array, _):
    q = _reference(boxes, head, z)
    return _dense_step(boxes, head, z, q, step), None


# Float32 sums over wide heads round at a scale set by the largest value, so atol follows it.
def _close(got: jax.Array, want: jax.Array):
    return jnp.allclose(got, want, rtol=1e-4, atol=1e-5 * jnp.abs(want).max())


def _batched(boxes: FuzzyBoxes, width: int):
    heads = jnp.stack([_head(boxes, width, seed) for seed in range(SEEDS)])
    zs = jnp.stack([_units(seed) for seed in range(SEEDS)])
    gs = jnp.stack([_gradient(width, seed) for seed in range(SEEDS)])
    return heads, zs, gs


class TestSgdUpdate:
    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_update_matches_dense_vjp(self, membership: Membership, width: int, fuzziness: float):
        """The in-place update equals head minus step times the dense head gradient."""
        boxes = _boxes(membership, fuzziness)
        head, z, g = _head(boxes, width), _units(), _gradient(width)
        got = sgd_boxes(boxes, head, z, g, STEP)
        assert got.shape == head.shape
        assert _close(got, _dense_step(boxes, head, z, g, STEP))

    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_update_matches_under_jit(self, membership: Membership, width: int, fuzziness: float):
        """Jitted, the update still matches the dense vjp update."""
        boxes = _boxes(membership, fuzziness)
        head, z, g = _head(boxes, width), _units(), _gradient(width)
        got = jax.jit(partial(sgd_boxes, boxes))(head, z, g, STEP)
        assert _close(got, _dense_step(boxes, head, z, g, STEP))

    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_update_matches_under_vmap(self, membership: Membership, width: int, fuzziness: float):
        """Each seed of a vmapped batch gets its own update, equal to the dense one."""
        boxes = _boxes(membership, fuzziness)
        heads, zs, gs = _batched(boxes, width)
        got = jax.vmap(partial(sgd_boxes, boxes), in_axes=(0, 0, 0, None))(heads, zs, gs, STEP)
        want = jax.vmap(partial(_dense_step, boxes), in_axes=(0, 0, 0, None))(heads, zs, gs, STEP)
        assert _close(got, want)


class TestReadForSgd:
    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_values_match_read_boxes(self, membership: Membership, width: int, fuzziness: float):
        """The forward values are those of read_boxes."""
        boxes = _boxes(membership, fuzziness)
        head, z = _head(boxes, width), _units()
        assert _close(read_for_sgd(boxes, head, z), read_boxes(boxes, head, z))

    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_units_gradient_matches_read_boxes(self, membership: Membership, width: int, fuzziness: float):
        """The units' gradient matches read_boxes, and nothing trains the head through the read."""
        boxes = _boxes(membership, fuzziness)
        head, z, g = _head(boxes, width), _units(), _gradient(width)
        got_head, got_z = jax.grad(partial(_loss, read_for_sgd, boxes, g), argnums=(0, 1))(head, z)
        want_z = jax.grad(partial(_loss, read_boxes, boxes, g), argnums=1)(head, z)
        assert jnp.array_equal(got_head, jnp.zeros_like(head))
        assert _close(got_z, want_z)

    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_units_gradient_matches_under_jit_and_vmap(self, membership: Membership, width: int, fuzziness: float):
        """Jitted and vmapped over seeds, the units' gradient still matches read_boxes."""
        boxes = _boxes(membership, fuzziness)
        heads, zs, gs = _batched(boxes, width)
        got = jax.jit(jax.vmap(partial(_z_gradient, read_for_sgd, boxes)))(heads, zs, gs)
        want = jax.jit(jax.vmap(partial(_z_gradient, read_boxes, boxes)))(heads, zs, gs)
        assert _close(got, want)


class TestFusedTraining:
    @pytest.mark.parametrize("membership, width, fuzziness", CASES)
    def test_scan_of_fused_steps_matches_dense_steps(self, membership: Membership, width: int, fuzziness: float):
        """Ten fused read-and-update steps end where ten dense vjp steps end."""
        boxes = _boxes(membership, fuzziness)
        head, z = _head(boxes, width), _units()
        fused = jax.lax.scan(partial(_fused_scan_step, boxes, STEP, z), head, None, length=STEPS)[0]
        dense = jax.lax.scan(partial(_dense_scan_step, boxes, STEP, z), head, None, length=STEPS)[0]
        assert _close(fused, dense)
