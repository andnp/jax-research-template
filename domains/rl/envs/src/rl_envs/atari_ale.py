"""Machado et al. 2018 Atari preprocessing exposed through the environment protocol.

The default action repeat, sticky-action probability, action set, no-op behavior and episode
frame limit follow the evaluation protocol in Machado et al. (2018).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import cast

import chex
import jax
import jax.numpy as jnp
from ale_py.vector_env import AtariVectorEnv
from rl_components.env_protocol import EnvReset, EnvSpec, EnvStep
from rl_components.structs import chex_struct

from rl_envs.frame_stack import FrameStackWrapper

type _XlaResetFn = Callable[
    [jax.Array, jax.Array | None, jax.Array | None],
    tuple[jax.Array, tuple[jax.Array, dict[str, jax.Array]]],
]
type _XlaStepFn = Callable[
    [jax.Array, jax.Array],
    tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]],
]


def _rom_id(game: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", game).lower().replace("__", "_")


def _make_vmap_guard[T](
    fn: Callable[..., T],
    *,
    op_name: str,
) -> Callable[..., T]:
    @jax.custom_batching.custom_vmap
    def guarded(*args: jax.Array) -> T:
        return fn(*args)

    @guarded.def_vmap
    def _reject_vmap(axis_size: int, in_batched: tuple[bool, ...], *args: jax.Array) -> tuple[T, object]:
        del axis_size, in_batched, args
        raise NotImplementedError(
            f"atari_ale.{op_name} wraps a stateful AtariVectorEnv handle and cannot be vmapped"
        )

    return guarded


@chex_struct(frozen=True)
class AleAtariConfig:
    """Atari environment configuration, defaulting to Machado et al. (2018)."""

    game: str
    frame_stack: int = 4
    frame_skip: int = 5
    max_episode_frames: int = 18_000
    grayscale: bool = True
    screen_size: int = 84
    terminal_on_life_loss: bool = False
    scale_obs: bool = False
    sticky_action_prob: float = 0.25
    full_action_space: bool = True
    noop_max: int = 0


class _AleXlaEnv:
    """Single-env ALE adapter backed by AtariVectorEnv.xla() FFI kernels."""

    _venv: AtariVectorEnv
    _handle: jax.Array
    _reset_call: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
    _step_call: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]
    _env_id: str
    _obs_shape: tuple[int, ...]
    _num_actions: int
    _grayscale: bool

    def __init__(self, config: AleAtariConfig) -> None:
        if config.scale_obs:
            raise ValueError("AleAtariConfig.scale_obs=True is not supported by AtariVectorEnv uint8 output")

        self._venv = AtariVectorEnv(
            game=_rom_id(config.game),
            num_envs=1,
            frameskip=config.frame_skip,
            stack_num=1,
            img_height=config.screen_size,
            img_width=config.screen_size,
            grayscale=config.grayscale,
            maxpool=config.frame_skip > 1,
            noop_max=config.noop_max,
            repeat_action_probability=config.sticky_action_prob,
            full_action_space=config.full_action_space,
            episodic_life=config.terminal_on_life_loss,
            reward_clipping=False,
            use_fire_reset=False,
            max_num_frames_per_episode=config.max_episode_frames,
        )
        handle, raw_xla_reset, raw_xla_step = self._venv.xla()
        xla_reset = cast(_XlaResetFn, raw_xla_reset)
        xla_step = cast(_XlaStepFn, raw_xla_step)
        self._handle = jnp.asarray(handle, dtype=jnp.uint8)
        self._env_id = f"ale:{config.game}"
        self._grayscale = config.grayscale
        channels = 1 if config.grayscale else 3
        self._obs_shape = (config.screen_size, config.screen_size, channels)
        self._num_actions = len(self._venv.ale.get_action_set())

        def _do_reset(handle_arg: jax.Array, seed_arg: jax.Array) -> tuple[jax.Array, jax.Array]:
            next_handle, (obs, _info) = xla_reset(handle_arg, seed_arg, None)
            return next_handle, obs

        def _do_step(
            handle_arg: jax.Array, action_arg: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            next_handle, (obs, rewards, terminations, truncations, _info) = xla_step(
                handle_arg, action_arg
            )
            return next_handle, obs, rewards, terminations, truncations

        self._reset_call = _make_vmap_guard(_do_reset, op_name="reset")
        self._step_call = _make_vmap_guard(_do_step, op_name="step")

    def _extract_obs(self, obs: jax.Array) -> jax.Array:
        if self._grayscale:
            return obs[0, 0, :, :, None]
        return obs[0, 0]

    def spec(self, params: None = None) -> EnvSpec:
        del params
        return EnvSpec(
            id=self._env_id,
            observation_shape=self._obs_shape,
            action_shape=(),
            observation_dtype=jnp.uint8,
            action_dtype=jnp.int32,
            num_actions=self._num_actions,
        )

    def reset(self, key: chex.PRNGKey, params: None = None) -> EnvReset[jax.Array, jax.Array]:
        del params
        seed = jax.random.randint(key, (1,), 0, jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
        next_handle, obs = self._reset_call(self._handle, seed)
        return EnvReset(observation=self._extract_obs(obs), state=next_handle)

    def step(
        self,
        key: chex.PRNGKey,
        state: jax.Array,
        action: jax.Array,
        params: None = None,
    ) -> EnvStep[jax.Array, jax.Array]:
        del key, params
        next_handle, obs, rewards, terminations, truncations = self._step_call(
            state, jnp.asarray(action, dtype=jnp.int32)[None]
        )
        return EnvStep(
            observation=self._extract_obs(obs),
            state=next_handle,
            reward=jnp.asarray(rewards[0], dtype=jnp.float32),
            terminated=jnp.asarray(terminations[0], dtype=jnp.bool_),
            truncated=jnp.asarray(truncations[0], dtype=jnp.bool_),
            info={},
        )


def make_atari_adapter(config: AleAtariConfig) -> FrameStackWrapper[jax.Array, jax.Array, jax.Array, None]:
    """Create an ALE Atari adapter conforming to EnvProtocol via AtariVectorEnv.xla()."""
    return FrameStackWrapper(_AleXlaEnv(config), n_frames=config.frame_stack)
