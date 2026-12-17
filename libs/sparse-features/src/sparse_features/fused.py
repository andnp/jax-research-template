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


def read_boxes(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, groups: int = 1):
    """Action values (..., groups · actions) from units z (..., units) and a head (groups · tilings · cells, actions).

    Group i reads its own contiguous tuples of units and its own slice of the head's rows, into its own actions.
    """
    _check_groups(boxes, z, groups)
    if not _fits(boxes, head):
        return _einsum(boxes, head, z, groups)
    q = _fused(boxes, groups, head, z.reshape(-1, z.shape[-1]))
    return q.reshape(*z.shape[:-1], groups * head.shape[-1])


def _check_groups(boxes: FuzzyBoxes, z: jax.Array, groups: int):
    tuples = z.shape[-1] // boxes.members
    if tuples % groups:
        raise ValueError(f'{tuples} unit tuples do not split into {groups} groups')


def _fits(boxes: FuzzyBoxes, head: jax.Array):
    tiling = boxes.tiling
    return (
        boxes.members == 2
        and tiling.membership in ('cliff', 'ramp')
        and tiling.fuzziness > 0
        and tiling.window <= 5
    )


def _einsum(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, groups: int):
    rows, values = boxes.rows(z)
    per_group = rows.shape[-1] // groups
    parts = [
        jnp.einsum(
            "...f,...fa->...a",
            values[..., i * per_group : (i + 1) * per_group],
            head[rows[..., i * per_group : (i + 1) * per_group]],
        )
        for i in range(groups)
    ]
    return jnp.concatenate(parts, axis=-1)


def _einsum_grad(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array, groups: int):
    return jax.vjp(partial(_einsum, boxes, groups=groups), head, z)[1](g)


def _config(boxes: FuzzyBoxes, groups: int):
    tiling = boxes.tiling
    ramp = 1.0 if tiling.membership == 'ramp' else 0.0
    return jnp.array([tiling.bins, tiling.tilings, tiling.fuzziness, boxes.members, ramp, groups], jnp.float32)


def _rust(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array):
    out = (jax.ShapeDtypeStruct((z.shape[0], groups * head.shape[-1]), head.dtype),)
    (q,) = jax.ffi.ffi_call("sparse_features_boxes_read", out, vmap_method="broadcast_all")(
        head, z, _config(boxes, groups)
    )
    return q


def _read(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array):
    return jax.lax.platform_dependent(
        head, z, cpu=partial(_rust, boxes, groups), default=partial(_einsum, boxes, groups=groups)
    )


_fused = jax.custom_vjp(_read, nondiff_argnums=(0, 1))


def _fused_fwd(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array):
    return _fused(boxes, groups, head, z), (head, z)


def _fused_bwd(boxes: FuzzyBoxes, groups: int, residuals: tuple[jax.Array, jax.Array], g: jax.Array):
    head, z = residuals
    dz = jax.lax.platform_dependent(
        head,
        z,
        g,
        cpu=partial(_rust_units_grad, boxes, groups),
        default=partial(_einsum_units_grad, boxes, groups),
    )
    dhead = jax.lax.platform_dependent(
        head,
        z,
        g,
        cpu=partial(_rust_table_grad, boxes, groups),
        default=partial(_einsum_table_grad, boxes, groups),
    )
    return dhead, dz


_fused.defvjp(_fused_fwd, _fused_bwd)


def sgd_boxes(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array, step: jax.Array, groups: int = 1):
    """The head after one step of size step down the gradient g (..., groups · actions) of read_boxes."""
    _check_groups(boxes, z, groups)
    flat_z = z.reshape(-1, z.shape[-1])
    flat_g = step * g.reshape(-1, g.shape[-1])
    if not _fits(boxes, head):
        return _einsum_sgd(boxes, head, flat_z, flat_g, groups)
    return jax.lax.platform_dependent(
        head,
        flat_z,
        flat_g,
        cpu=partial(_rust_sgd, boxes, groups),
        default=partial(_einsum_sgd, boxes, groups=groups),
    )


def _einsum_sgd(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array, g: jax.Array, groups: int):
    return head - _einsum_grad(boxes, head, z, g, groups)[0]


def _rust_sgd(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array, g: jax.Array):
    out = (jax.ShapeDtypeStruct(head.shape, head.dtype),)
    call = jax.ffi.ffi_call("sparse_features_boxes_sgd", out, vmap_method="broadcast_all", input_output_aliases={0: 0})
    (new_head,) = call(head, z, _config(boxes, groups), g)
    return new_head


def _rust_units_grad(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array, g: jax.Array):
    out = (jax.ShapeDtypeStruct(z.shape, z.dtype),)
    (dz,) = jax.ffi.ffi_call("sparse_features_boxes_units_grad", out, vmap_method="broadcast_all")(
        head, z, _config(boxes, groups), g
    )
    return dz


def _einsum_units_grad(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array, g: jax.Array):
    return _einsum_grad(boxes, head, z, g, groups)[1]


def _rust_table_grad(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array, g: jax.Array):
    return _rust_sgd(boxes, groups, jnp.zeros_like(head), z, -g)


def _einsum_table_grad(boxes: FuzzyBoxes, groups: int, head: jax.Array, z: jax.Array, g: jax.Array):
    return _einsum_grad(boxes, head, z, g, groups)[0]
