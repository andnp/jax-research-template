"""Smoke tests for the XLA-backed ALE adapter: shapes, rolling, episodes, and vmap guard."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from rl_components.agent_protocol import AgentStep
from rl_components.env_protocol import EnvSpec
from rl_components.loop import run
from rl_components.timestep import Timestep
from rl_envs.atari_ale import AleAtariConfig, make_atari_adapter

FRAME_STACK = 4
SCREEN_SIZE = 84
OBSERVATION_SHAPE = (FRAME_STACK, SCREEN_SIZE, SCREEN_SIZE, 1)


class _RandomProbeAgent:
    def init(self, key: jax.Array, spec: EnvSpec) -> jax.Array:
        del spec
        return key

    def step(
        self,
        state: jax.Array,
        timestep: Timestep[jax.Array],
        step_index: jax.Array,
    ) -> AgentStep[jax.Array, jax.Array]:
        del timestep, step_index
        next_key, action_key = jax.random.split(state)
        action = jax.random.randint(action_key, (), 0, 4, dtype=jnp.int32)
        return AgentStep(state=next_key, action=action, metrics={})


def test_ale_adapter_reset_and_step_shapes() -> None:
    """Reset stacks a fresh frame n_frames times and step emits scalar reward/flags."""
    config = AleAtariConfig(game="Pong", frame_stack=FRAME_STACK, frame_skip=4)
    env = make_atari_adapter(config)

    spec = env.spec()
    assert spec.num_actions is not None and spec.num_actions > 0
    assert tuple(spec.observation_shape) == OBSERVATION_SHAPE

    reset_out = env.reset(jax.random.key(0))
    assert reset_out.observation.shape == OBSERVATION_SHAPE
    assert jnp.all(reset_out.observation[0] == reset_out.observation[-1]), (
        "reset stacks the fresh observation n_frames times, which is what makes the loop's "
        "boundary reset sufficient without a wrapper-side refill"
    )

    action = jnp.asarray(0, dtype=jnp.int32)
    step_out = env.step(jax.random.key(1), reset_out.state, action)
    assert step_out.observation.shape == OBSERVATION_SHAPE
    assert step_out.reward.shape == ()
    assert step_out.terminated.shape == ()
    assert step_out.truncated.shape == ()


def test_ale_adapter_rgb_observation_shape() -> None:
    """Grayscale=False preserves the 3-channel trailing dimension."""
    env = make_atari_adapter(AleAtariConfig(game="Pong", frame_stack=FRAME_STACK, grayscale=False))

    spec = env.spec()
    assert tuple(spec.observation_shape) == (FRAME_STACK, SCREEN_SIZE, SCREEN_SIZE, 3)

    reset_out = env.reset(jax.random.key(0))
    assert reset_out.observation.shape == (FRAME_STACK, SCREEN_SIZE, SCREEN_SIZE, 3)


def test_ale_adapter_step_rolls_the_frame_stack() -> None:
    """Step shifts the stack and never refills it, so the loop owns the boundary alone."""
    env = make_atari_adapter(AleAtariConfig(game="Pong", frame_stack=FRAME_STACK, frame_skip=4))

    reset_out = env.reset(jax.random.key(0))
    step_out = env.step(jax.random.key(1), reset_out.state, jnp.asarray(0, dtype=jnp.int32))

    assert jnp.array_equal(step_out.observation[:-1], reset_out.observation[1:])
    assert step_out.info == {}, "the bridge's observation is the true one, so it smuggles nothing in info"


def test_losing_a_life_does_not_end_the_atari_episode() -> None:
    """With terminal_on_life_loss=False, Breakout runs far past the first life loss."""
    life_loss_env = make_atari_adapter(
        AleAtariConfig(
            game="Breakout",
            frame_skip=4,
            sticky_action_prob=0.0,
            full_action_space=False,
            terminal_on_life_loss=True,
        )
    )
    game_over_env = make_atari_adapter(
        AleAtariConfig(
            game="Breakout",
            frame_skip=4,
            sticky_action_prob=0.0,
            full_action_space=False,
            terminal_on_life_loss=False,
        )
    )
    agent = _RandomProbeAgent()

    def _run_life_loss(key: jax.Array):
        return run(agent, life_loss_env, key, steps=400, gamma=0.99)

    def _run_game_over(key: jax.Array):
        return run(agent, game_over_env, key, steps=400, gamma=0.99)

    _, life_metrics = jax.jit(_run_life_loss)(jax.random.key(1))
    _, game_metrics = jax.jit(_run_game_over)(jax.random.key(1))

    life_ends = jnp.where(life_metrics["loop/terminated"])[0]
    game_ends = jnp.where(game_metrics["loop/terminated"])[0]
    assert life_ends.size > 0, "Breakout did not lose a life under terminal_on_life_loss=True"
    first_life_loss = int(life_ends[0])
    assert game_ends.size == 0 or int(game_ends[0]) > first_life_loss


def test_ale_adapter_rejects_vmap_loudly() -> None:
    """Seed-level vmap fails at trace time instead of corrupting the FFI handle."""
    env = make_atari_adapter(AleAtariConfig(game="Pong", frame_skip=4))
    agent = _RandomProbeAgent()
    keys = jax.random.split(jax.random.key(0), 2)

    def _run_one(key: jax.Array):
        return run(agent, env, key, steps=4, gamma=0.99)

    with pytest.raises(NotImplementedError, match="cannot be vmapped"):
        jax.jit(jax.vmap(_run_one))(keys)
