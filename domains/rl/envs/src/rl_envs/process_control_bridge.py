"""Process control benchmark environment bridge.

Wraps a migrated ``process_control_benchmarks`` ``Environment`` into the
canonical ``rl_components.env_protocol.EnvProtocol`` interface.

Usage::

    from rl_envs.process_control_bridge import make_process_control_env

    env = make_process_control_env("bsm1")
    spec = env.spec()
"""

from __future__ import annotations

from collections.abc import Callable
from math import prod
from typing import Any

import chex
import jax
import jax.numpy as jnp
from process_control_benchmarks.environment import Environment
from process_control_benchmarks.registry import (
    BENCHMARK_REGISTRY as MIGRATED_BENCHMARK_REGISTRY,
)
from process_control_benchmarks.registry import (
    BenchmarkEntry as MigratedBenchmarkEntry,
)
from process_control_benchmarks.registry import (
    create_environment,
)
from rl_components.env_protocol import EnvReset, EnvSpec, EnvStep


def _broadcast_action_bounds(
    action_low: jax.Array | float | tuple[float, ...] | None,
    action_high: jax.Array | float | tuple[float, ...] | None,
    action_dim: int,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Broadcast optional scalar or vector action bounds to ``(action_dim,)``."""
    if (action_low is None) != (action_high is None):
        raise ValueError("action_low and action_high must be provided together")
    if action_low is None or action_high is None:
        return None, None
    low = jnp.broadcast_to(jnp.asarray(action_low, dtype=jnp.float32), (action_dim,))
    high = jnp.broadcast_to(jnp.asarray(action_high, dtype=jnp.float32), (action_dim,))
    return low, high


type ProcessControlResetFn[StateT] = Callable[[chex.PRNGKey], tuple[StateT, jax.Array]]
type ProcessControlStepFn[StateT] = Callable[
    [StateT, jax.Array, chex.PRNGKey],
    tuple[StateT, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]],
]


class ProcessControlEnv[StateT]:
    """Adapts a process control benchmark to ``rl_components.env_protocol.EnvProtocol``.

    Process-control benchmarks use::

        reset(rng) -> (state, obs)
        step(state, action, rng) -> (state, obs, reward, done, info)

    The benchmarks FUSE termination and truncation into that single ``done`` flag and
    expose nothing that distinguishes the two, so ``step`` reports ``terminated=done``
    and ``truncated=False`` always. No distinction is invented here: an optimistic
    mapping would bootstrap across real terminations. A benchmark that grows a genuine
    time limit must surface it explicitly before ``truncated`` can become nonzero.

    Observation and action dtypes are ``float32``, matching the arrays the benchmarks
    return; shapes and the optional action bounds come from the benchmark registry.
    """

    def __init__(
        self,
        reset_fn: ProcessControlResetFn[StateT],
        step_fn: ProcessControlStepFn[StateT],
        obs_dim: int,
        action_dim: int,
        env_id: str = "process_control",
        action_low: jax.Array | float | tuple[float, ...] | None = None,
        action_high: jax.Array | float | tuple[float, ...] | None = None,
    ) -> None:
        self._reset_fn = reset_fn
        self._step_fn = step_fn
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._env_id = env_id
        self._action_low, self._action_high = _broadcast_action_bounds(action_low, action_high, action_dim)

    def spec(self, params: object | None = None) -> EnvSpec:
        del params
        return EnvSpec(
            id=self._env_id,
            observation_shape=(self._obs_dim,),
            action_shape=(self._action_dim,),
            observation_dtype=jnp.float32,
            action_dtype=jnp.float32,
            action_low=self._action_low,
            action_high=self._action_high,
        )

    def reset(self, key: chex.PRNGKey, params: object | None = None) -> EnvReset[jax.Array, StateT]:
        del params
        state, observation = self._reset_fn(key)
        return EnvReset(observation=observation, state=state)

    def step(
        self,
        key: chex.PRNGKey,
        state: StateT,
        action: jax.Array,
        params: object | None = None,
    ) -> EnvStep[jax.Array, StateT]:
        del params
        next_state, observation, reward, done, info = self._step_fn(state, action, key)
        truncated = jnp.asarray(info.get("truncated", False), dtype=bool)
        terminated = jnp.asarray(done, dtype=bool) & ~truncated
        return EnvStep(
            observation=observation,
            state=next_state,
            reward=jnp.asarray(reward),
            terminated=terminated,
            truncated=truncated,
            info=info,
        )


def get_process_control_benchmark_entry(name: str) -> MigratedBenchmarkEntry:
    """Resolve benchmark metadata from the migrated registry."""
    matches = tuple(entry for entry in MIGRATED_BENCHMARK_REGISTRY if entry.name == name)
    if not matches:
        available = tuple(entry.name for entry in MIGRATED_BENCHMARK_REGISTRY)
        raise ValueError(f"Unknown process-control benchmark {name!r}. Available: {available}")
    return matches[0]


def _build_migrated_benchmark(
    entry: MigratedBenchmarkEntry,
    config_overrides: dict[str, Any],
) -> tuple[Callable, Callable, int, jax.Array, jax.Array, int]:
    environment_config = {name: value for name, value in config_overrides.items() if name != "scenario"}
    environment = create_environment(entry, environment_config)
    if not isinstance(environment, Environment):
        raise TypeError(f"benchmark {entry.name!r} factory must return an Environment")
    params = environment.default_params()

    def reset(key: chex.PRNGKey):
        observation, state = environment.reset(key, params)
        return state, observation

    def step(state: object, action: jax.Array, key: chex.PRNGKey):
        observation, next_state, reward, done, info = environment.step(key, state, action, params)
        return next_state, info["terminal_observation"], reward, done, dict(info)

    observation_space = environment.observation_space
    action_space = environment.action_space
    return reset, step, prod(action_space.shape), action_space.low.reshape(-1), action_space.high.reshape(-1), prod(observation_space.shape)


def make_process_control_env(name: str, /, **config_overrides: Any) -> ProcessControlEnv[object]:
    """Create an ``EnvProtocol`` process-control environment by benchmark name.

    Args:
        name: benchmark name (e.g. "bsm1", "chlorine", "membrane_fouling")
        **config_overrides: keyword overrides for the benchmark config

    Returns:
        ProcessControlEnv wrapping the named benchmark.
    """
    entry = get_process_control_benchmark_entry(name)
    reset_fn, step_fn, action_dim, action_low, action_high, observation_dim = _build_migrated_benchmark(
        entry,
        config_overrides,
    )

    scenario = config_overrides.get("scenario")
    env_id = f"process_control:{entry.name}"
    if scenario is not None:
        env_id = f"{env_id}:{scenario}"

    return ProcessControlEnv(
        reset_fn=reset_fn,
        step_fn=step_fn,
        obs_dim=observation_dim,
        action_dim=action_dim,
        env_id=env_id,
        action_low=action_low,
        action_high=action_high,
    )
