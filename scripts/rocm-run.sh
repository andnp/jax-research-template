#!/usr/bin/env bash
# Run a command under ROCm JAX without changing the shared environment:
#   core/scripts/rocm-run.sh research experiment run sweep.py --spec my_sweep --devices gpu
set -euo pipefail

# The 0.12.1 plugin needs rocm>=7.14, which AMD has not published for gfx110X; 0.12.0 runs on 7.13.
JAX_VERSION="${ROCM_JAX_VERSION:-0.12.0}"
ROCM_VERSION="${ROCM_SDK_VERSION:-7.13.0}"
ROCM_INDEX="${ROCM_INDEX:-https://repo.amd.com/rocm/whl/gfx110X-all/}"

# Hide the integrated GPU, which ROCm does not support, and turn off XLA command buffers (HIP graphs),
# which abort on ROCm 7.2 and are not yet proven on 7.13.
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer="

exec uv run --index "$ROCM_INDEX" --index-strategy unsafe-best-match \
  --with "rocm[libraries]==$ROCM_VERSION" \
  --with "jax==$JAX_VERSION" --with "jaxlib==$JAX_VERSION" \
  --with "jax-rocm7-plugin==$JAX_VERSION" --with "jax-rocm7-pjrt==$JAX_VERSION" \
  "$@"
