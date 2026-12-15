# Technical Specification: Sparse Feature Layers

## 1. Purpose

`sparse_features` holds the feature layers of classic linear RL in a form deep
networks can use: fuzzy tiling (FTA) first, tile coding and prototype layers
later. Each layer has two forms:

- **Active features:** the few features an input excites, as table rows and
  values. Sparse heads read and learn through this form.
- **Dense features:** every feature's value from the definition. Tests check the
  active form against it.

The library also owns the **fused head**: one op from a layer's inputs straight
to action values through a table of weights, with its own forward and backward
passes. On CPU it runs a Rust kernel; elsewhere it runs the same arithmetic in
JAX. Callers see one op, and platform handling stays inside the package.

Out of scope: optimisers, learning rules and agents. They stay in `rl-agents`
and in projects.

## 2. Package layout

`libs/sparse-features` is a maturin package with a mixed Rust/Python layout:

- `rust/`: the `sparse_features_native` crate (pyo3, `pulp`), built into the
  extension module `sparse_features._native`.
- `src/sparse_features/`: the Python modules. `__init__.py` is empty.

The extension exposes the XLA FFI handlers as PyCapsules. Nothing loads a
shared library by path. `uv sync` builds the crate, so a Rust toolchain is a
build requirement for the workspace.

## 3. Public API

`sparse_features.fta` (moved unchanged from `classic-features-deep-rl`):

- `FuzzyTiling(bins, tilings=1, fuzziness=1.0)`: `active`, `rows`, `windows`,
  `dense`, `lowers`, `value`, `delta`, `window`.
- `FuzzyBoxes(tiling, members=1)`: `rows`, `dense`, `shifts`, `cells`.

`sparse_features.fused`:

- `read_boxes(boxes: FuzzyBoxes, head: jax.Array, z: jax.Array)`: returns
  `q` of shape `(..., actions)`, where `z` is `(..., units)` in `[-1, 1]` and
  `head` is `(groups · tilings · cells, actions)`, with `groups = units / members`.
  It equals `einsum('...f,...fa->...a', values, head[rows])` with
  `rows, values = boxes.rows(z)`, and is differentiable in `head` and `z`.

## 4. CPU/GPU contract

- `read_boxes` is a `jax.custom_vjp`. Its forward and backward passes each
  choose their implementation at lowering with `jax.lax.platform_dependent`:
  the FFI targets on CPU, the JAX einsum and its VJP on every other platform.
- The Rust kernel supports `members == 2`, a window of at most 5 bins and at
  most 8 actions. Other configurations use the JAX path on every platform;
  the choice is static, made from `boxes` and `head.shape`.
- The FFI calls use `vmap_method="broadcast_all"`. The kernel loops over the
  leading batch dimensions, so vmapping over independent runs costs one call.
- The kernel picks its instruction set at run time with `pulp` (AVX-512,
  AVX2, NEON or scalar). It reads each window row as whole vectors when they
  hold at least 8 floats, and falls back to a per-cell kernel otherwise.
  `SPARSE_FEATURES_SIMD=scalar|v3|v4` forces a level, so benchmarks can time
  narrower hardware.

## 5. Tests

- `tests/small/test_sparse_features_fta.py`: the active form matches the
  dense form (moved from the project).
- `tests/medium/test_sparse_features_fused.py`: under `jit`, `read_boxes` and
  its gradients match the einsum reference. Cases cover interior and edge
  inputs (`z` at `±1`, windows clipped by the grid), `vmap` over runs, every
  forced SIMD level, and configurations that take the JAX path.
