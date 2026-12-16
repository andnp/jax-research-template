"""The fused boxes read must match the einsum over FuzzyBoxes.rows, in value and in gradient, on every path."""

import os
import subprocess
import sys
from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import pytest
from sparse_features.fta import FuzzyBoxes, FuzzyTiling, Membership
from sparse_features.fused import read_boxes

Read = Callable[[FuzzyBoxes, jax.Array, jax.Array], jax.Array]

MEMBERSHIPS: list[Membership] = ["cliff", "ramp"]


def _pairs(membership: Membership = "cliff") -> FuzzyBoxes:
    return FuzzyBoxes(FuzzyTiling(bins=16, tilings=4, fuzziness=1.0, membership=membership), members=2)


PAIRS = _pairs()


def _reference(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    rows, values = boxes.rows(z)
    return jnp.einsum("...f,...fa->...a", values, head[rows])


def _head(boxes: FuzzyBoxes, units: int, actions: int, seed: int = 1):
    tables = units // boxes.members * boxes.tiling.tilings
    return jax.random.normal(jax.random.key(seed), (tables * boxes.cells, actions))


def _units(shape: tuple[int, ...], seed: int = 0):
    return jnp.tanh(2.0 * jax.random.normal(jax.random.key(seed), shape))


def _loss(read: Read, boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    return (read(boxes, head, z) ** 2).sum()


# Float32 sums over wide heads round at a scale set by the largest gradient, so atol follows it.
def _grads_match(got: jax.Array, want: jax.Array):
    return jnp.allclose(got, want, rtol=1e-4, atol=1e-3 + 1e-6 * jnp.abs(want).max())


def _assert_matches(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    q = jax.jit(read_boxes, static_argnums=0)(boxes, head, z)
    expected = _reference(boxes, head, z)
    assert q.shape == expected.shape
    assert jnp.allclose(q, expected, rtol=1e-5, atol=1e-4)

    grads = jax.jit(jax.grad(partial(_loss, read_boxes, boxes), argnums=(0, 1)))(head, z)
    expected_grads = jax.grad(partial(_loss, _reference, boxes), argnums=(0, 1))(head, z)
    for got, want in zip(grads, expected_grads, strict=True):
        assert _grads_match(got, want)


class TestMatchesEinsum:
    @pytest.mark.parametrize("membership", MEMBERSHIPS)
    @pytest.mark.parametrize("actions", [3, 16, 64])
    def test_interior_inputs(self, membership: Membership, actions: int):
        """A batch of units well inside [-1, 1] reads and backpropagates as the einsum does."""
        boxes = _pairs(membership)
        _assert_matches(boxes, _head(boxes, 16, actions), _units((64, 16)))

    @pytest.mark.parametrize("membership", MEMBERSHIPS)
    @pytest.mark.parametrize("edge", [-1.0, 1.0, -0.999, 0.999])
    @pytest.mark.parametrize("actions", [3, 16, 64])
    def test_edges_of_the_grid(self, membership: Membership, edge: float, actions: int):
        """Units on and next to ±1, where windows are clipped by the grid, still match."""
        boxes = _pairs(membership)
        z = _units((16, 16)).at[::2].set(edge)
        _assert_matches(boxes, _head(boxes, 16, actions), z)

    @pytest.mark.parametrize("membership", MEMBERSHIPS)
    @pytest.mark.parametrize("fuzziness", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("actions", [4, 16, 64])
    def test_every_window_width(self, membership: Membership, fuzziness: float, actions: int):
        """Windows of 3 and 5 bins, and the narrowest fuzziness, take the kernel and match."""
        boxes = FuzzyBoxes(FuzzyTiling(bins=8, tilings=3, fuzziness=fuzziness, membership=membership), members=2)
        _assert_matches(boxes, _head(boxes, 8, actions), _units((40, 8)))

    @pytest.mark.parametrize("membership", MEMBERSHIPS)
    @pytest.mark.parametrize("actions", [3, 16, 64])
    def test_single_sample(self, membership: Membership, actions: int):
        """Units without a batch axis give one row of action values."""
        boxes = _pairs(membership)
        _assert_matches(boxes, _head(boxes, 16, actions), _units((16,)))

    @pytest.mark.parametrize("membership", MEMBERSHIPS)
    @pytest.mark.parametrize("actions", [3, 16, 64])
    def test_vmapped_runs(self, membership: Membership, actions: int):
        """Independent runs, each with its own head, read through one vmapped call."""
        boxes = _pairs(membership)
        runs = 5
        heads = jnp.stack([_head(boxes, 16, actions, seed) for seed in range(runs)])
        z = _units((runs, 32, 16))
        q = jax.jit(jax.vmap(partial(read_boxes, boxes)))(heads, z)
        assert jnp.allclose(q, jax.vmap(partial(_reference, boxes))(heads, z), rtol=1e-5, atol=1e-4)

        grads = jax.jit(jax.vmap(jax.grad(partial(_loss, read_boxes, boxes), argnums=(0, 1))))(heads, z)
        expected = jax.vmap(jax.grad(partial(_loss, _reference, boxes), argnums=(0, 1)))(heads, z)
        for got, want in zip(grads, expected, strict=True):
            assert _grads_match(got, want)


class TestJaxPath:
    @pytest.mark.parametrize(
        ("boxes", "actions"),
        [
            (FuzzyBoxes(FuzzyTiling(bins=8, tilings=2), members=1), 3),
            (FuzzyBoxes(FuzzyTiling(bins=8, tilings=2, fuzziness=0.0), members=2), 3),
            (FuzzyBoxes(FuzzyTiling(bins=8, tilings=2, fuzziness=2.0, membership="hat"), members=2), 3),
        ],
        ids=["single-members", "crisp", "hat"],
    )
    def test_configurations_the_kernel_lacks(self, boxes: FuzzyBoxes, actions: int):
        """Configurations outside the kernel's support still read correctly, through JAX."""
        _assert_matches(boxes, _head(boxes, 16, actions), _units((24, 16)))

    def test_other_platforms_never_call_the_kernel(self):
        """Lowered for a GPU, neither the read nor its gradient refers to the CPU kernels."""
        grad = jax.jit(jax.grad(partial(_loss, read_boxes, PAIRS), argnums=(0, 1)))
        lowered = grad.trace(_head(PAIRS, 16, 3), _units((8, 16))).lower(lowering_platforms=("cuda",))
        assert "sparse_features" not in lowered.as_text()


@pytest.mark.skipif("SPARSE_FEATURES_SIMD" in os.environ, reason="already running at a forced level")
@pytest.mark.parametrize("level", ["scalar", "v3"])
def test_forced_simd_levels(level: str):
    """Rerun this module at a forced instruction set, so the per-cell and AVX2 kernels are checked on any CPU."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-q", "-p", "no:cacheprovider"],
        env=os.environ | {"SPARSE_FEATURES_SIMD": level},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-2000:]
