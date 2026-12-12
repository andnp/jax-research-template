from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control_benchmarks.environment import EnvParams, EnvState
from process_control_benchmarks.spaces import BoundedArraySpace


def test_bounded_space_samples_float32_values_within_declared_bounds() -> None:
    """The public space contract samples arrays inside the declared box.

    Repeated keys must produce the same sample for compiled environment resets.
    """
    space = BoundedArraySpace(shape=(2,), low=(-1.0, 0.0), high=(1.0, 2.0))

    first = space.sample(jax.random.key(7))
    second = space.sample(jax.random.key(7))

    assert first.shape == (2,)
    assert first.dtype == jnp.float32
    assert bool(space.contains(first))
    assert bool(jnp.array_equal(first, second))
    assert not bool(space.contains(jnp.array((0.0, 3.0), dtype=jnp.float32)))


def test_bounded_space_rejects_invalid_bounds() -> None:
    """Space bounds must be finite, ordered, and match the declared shape."""
    with pytest.raises(ValueError, match="space bounds"):
        BoundedArraySpace(shape=(1,), low=(2.0,), high=(1.0,))

    with pytest.raises(ValueError):
        BoundedArraySpace(shape=(2,), low=(0.0, 0.0, 0.0), high=(1.0, 1.0, 1.0))


def test_environment_state_and_params_are_jax_pytrees() -> None:
    """Environment state and numeric parameters remain dynamic JAX inputs."""
    state = EnvState(
        handle=jnp.array(1.0),
        scenario_state=jnp.array(2.0),
        time_index=jnp.array(4, dtype=jnp.int32),
        episode_step=jnp.array(5, dtype=jnp.int32),
    )
    params = EnvParams(
        model_params={"rate": jnp.array(6.0)},
        scenario_params={"drift": jnp.array(7.0)},
        constants={"weight": jnp.array(8.0)},
    )

    def advance(state_value: EnvState, params_value: EnvParams) -> tuple[EnvState, jax.Array]:
        next_state = replace(state_value, time_index=state_value.time_index + 1)
        return next_state, params_value.model_params["rate"] + params_value.constants["weight"]

    next_state, result = jax.jit(advance)(state, params)

    assert int(next_state.time_index) == 5
    assert float(result) == 14.0
    assert jax.tree_util.tree_structure(next_state) == jax.tree_util.tree_structure(state)
