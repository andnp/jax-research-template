"""Fused reads of a sparse head through fuzzy boxes: one op from the units straight to action values.

On CPU the op runs the Rust kernels; on every other platform it runs the same arithmetic in JAX.
"""

from functools import partial

import jax
import jax.numpy as jnp

from sparse_features import _native
from sparse_features.fta import FuzzyBoxes

for _name, _target in _native.targets().items():
    jax.ffi.register_ffi_target(_name, _target, platform="cpu")


def read_boxes(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    """Action values (..., actions) from units z (..., units) and a head (groups · tilings · cells, actions)."""
    if not _fits(boxes, head):
        return _einsum(boxes, head, z)
    q = _fused(boxes, head, z.reshape(-1, z.shape[-1]))
    return q.reshape(*z.shape[:-1], head.shape[-1])


def _fits(boxes: FuzzyBoxes, head: jax.Array):
    tiling = boxes.tiling
    return (
        boxes.members == 2
        and tiling.membership in ('cliff', 'ramp')
        and tiling.fuzziness > 0
        and tiling.window <= 5
        and head.shape[-1] <= 8
    )


def _einsum(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    rows, values = boxes.rows(z)
    return jnp.einsum("...f,...fa->...a", values, head[rows])


def _einsum_grad(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array):
    return jax.vjp(partial(_einsum, boxes), head, z)[1](g)


def _config(boxes: FuzzyBoxes):
    tiling = boxes.tiling
    ramp = 1.0 if tiling.membership == 'ramp' else 0.0
    return jnp.array([tiling.bins, tiling.tilings, tiling.fuzziness, boxes.members, ramp], jnp.float32)


def _rust(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    out = (jax.ShapeDtypeStruct((z.shape[0], head.shape[-1]), head.dtype),)
    (q,) = jax.ffi.ffi_call("sparse_features_boxes_read", out, vmap_method="broadcast_all")(head, z, _config(boxes))
    return q


def _rust_grad(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array):
    outs = (jax.ShapeDtypeStruct(head.shape, head.dtype), jax.ShapeDtypeStruct(z.shape, z.dtype))
    call = jax.ffi.ffi_call("sparse_features_boxes_read_grad", outs, vmap_method="broadcast_all")
    dhead, dz = call(head, z, _config(boxes), g)
    return dhead, dz


def _read(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    return jax.lax.platform_dependent(head, z, cpu=partial(_rust, boxes), default=partial(_einsum, boxes))


_fused = jax.custom_vjp(_read, nondiff_argnums=(0,))


def _fused_fwd(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array):
    return _fused(boxes, head, z), (head, z)


def _fused_bwd(boxes: FuzzyBoxes, residuals: tuple[jax.Array, jax.Array], g: jax.Array):
    head, z = residuals
    return jax.lax.platform_dependent(head, z, g, cpu=partial(_rust_grad, boxes), default=partial(_einsum_grad, boxes))


_fused.defvjp(_fused_fwd, _fused_bwd)
