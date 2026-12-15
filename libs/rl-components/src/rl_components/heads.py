"""Output heads for RL networks (dueling, epsilon-greedy, multi-head readout)."""

from __future__ import annotations

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import Array
from jax_nn.initializers import output_orthogonal, stable_orthogonal
from jax_nn.typed_module import TypedApply


class DuelingHead(TypedApply[Array], nn.Module):
    """Dueling network head (Wang et al., 2016).

    Separates state-value and advantage streams:

    .. math::

        Q(s, a) = V(s) + A(s, a) - \\frac{1}{|\\mathcal{A}|}
                  \\sum_{a'} A(s, a')

    Each stream has one hidden layer followed by a linear projection.

    Attributes:
        action_dim: Number of discrete actions.
        hidden_features: Width of each stream's hidden layer.
        dtype: Computation dtype.
    """

    action_dim: int
    hidden_features: int = 512
    dtype: jax.typing.DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: Array) -> Array:
        """Compute Q-values from shared features.

        Args:
            x: Feature tensor, shape ``(..., feature_dim)``.

        Returns:
            Q-values, shape ``(..., action_dim)``.
        """
        v = nn.Dense(
            self.hidden_features,
            kernel_init=stable_orthogonal(),
            dtype=self.dtype,
        )(x)
        v = nn.relu(v)
        v = nn.Dense(1, kernel_init=output_orthogonal(), dtype=self.dtype)(v)

        a = nn.Dense(
            self.hidden_features,
            kernel_init=stable_orthogonal(),
            dtype=self.dtype,
        )(x)
        a = nn.relu(a)
        a = nn.Dense(
            self.action_dim,
            kernel_init=output_orthogonal(),
            dtype=self.dtype,
        )(a)

        return v + (a - jnp.mean(a, axis=-1, keepdims=True))


def shift_head_readout(
    params: dict[str, Array], *, kernel_name: str, kernel_axis: int, bias_name: str | None = None
) -> dict[str, Array]:
    """Rotate a shared multi-head readout's head axis by one position."""
    def shift_head_axis(tree: Array, axis: int) -> Array:
        dst = (slice(None),) * axis + (slice(None, -1),)
        src = (slice(None),) * axis + (slice(1, None),)
        return tree.at[dst].set(tree[src])

    new_params = {**params, kernel_name: shift_head_axis(params[kernel_name], axis=kernel_axis)}
    if bias_name is not None:
        new_params[bias_name] = shift_head_axis(params[bias_name], axis=0)
    return new_params


def _init_multi_head_kernel(
    num_heads: int, head_shape: tuple[int, ...]
) -> nn.initializers.Initializer:
    """``lecun_normal`` computed on the flattened ``(width, num_heads * prod(head_shape))``
    fan shape, then reshaped so the stored kernel keeps ``num_heads`` as its own axis --
    the shape :func:`rl_components.heads.shift_head_readout` needs to shift whole heads."""
    flat = math.prod(head_shape)

    def init(key: Array, shape: tuple[int, ...], dtype: jax.typing.DTypeLike = jnp.float32) -> Array:
        width = shape[0]
        flat_kernel = nn.initializers.lecun_normal()(key, (width, num_heads * flat), dtype)
        return flat_kernel.reshape(shape)

    return init


class MultiHeadReadout(TypedApply[Array], nn.Module):
    """Linear multi-head readout over shared trunk features.

    One einsum over a ``(width, num_heads, *head_shape)`` kernel produces every head's
    ``head_shape``-shaped output: ``head_shape=()`` gives a per-head scalar (an SAC-style
    Q- or H-head), ``head_shape=(action_dim,)`` a per-head action-value vector (a QRC-style
    Q- or H-head). :func:`rl_components.heads.shift_head_readout` rotates its ``kernel``/``bias``
    params along their ``num_heads`` axis to advance a Bellman-iteration chain by one head.
    """

    num_heads: int
    head_shape: tuple[int, ...] = ()
    use_bias: bool = True

    @nn.compact
    def __call__(self, phi: Array) -> Array:
        width = phi.shape[-1]
        flat = math.prod(self.head_shape)
        kernel = self.param(
            "kernel", _init_multi_head_kernel(self.num_heads, self.head_shape), (width, self.num_heads, *self.head_shape)
        )
        out = jnp.einsum("...f,fh->...h", phi, kernel.reshape(width, self.num_heads * flat))
        out = out.reshape((*phi.shape[:-1], self.num_heads, *self.head_shape))
        if self.use_bias:
            out = out + self.param("bias", nn.initializers.zeros, (self.num_heads, *self.head_shape))
        return out


def epsilon_greedy_action(
    q_values: Array,
    epsilon: Array | float,
    *,
    key: Array,
) -> Array:
    """Select an action using epsilon-greedy policy (JIT-compatible).

    With probability ``epsilon``, selects a uniform random action.
    Otherwise, selects the greedy (argmax Q) action.

    Uses ``jnp.where`` for JIT compatibility — both branches are
    evaluated but only one result is returned.

    Args:
        q_values: Q-value predictions, shape ``(num_actions,)``
            or ``(batch, num_actions)``.
        epsilon: Exploration rate in ``[0, 1]``. Can be a scalar or
            a JAX traced value (e.g., from a schedule).
        key: PRNG key for random action sampling.
    """
    key_choice, key_action = jax.random.split(key)
    num_actions = q_values.shape[-1]
    greedy_action = jnp.argmax(q_values, axis=-1)
    random_action = jax.random.randint(key_action, greedy_action.shape, 0, num_actions)
    is_greedy = jax.random.uniform(key_choice, greedy_action.shape) >= epsilon
    return jnp.where(is_greedy, greedy_action, random_action)
