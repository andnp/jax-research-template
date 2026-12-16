"""No ``EnvProtocol`` adapter may reset inside ``step``; the boundary belongs to the loop.

This is the invariant the whole adapter migration rests on. :func:`rl_components.loop.run`
reads the observation a transition actually reached, stores it as
``Timestep.bootstrap_observation``, and only then performs its own reset. An adapter that
fuses a reset into ``step`` -- which is what Gymnax's ``Environment.step`` and Brax's
``AutoResetWrapper`` do natively -- hands the loop the *next* episode's first observation
in place of the terminal one. Training continues, and every terminal transition bootstraps
from the start of the following episode.

Each adapter here is driven to a boundary and asked two questions a fused reset cannot
answer correctly:

- is the returned observation the terminal one, rather than what ``reset`` produces?
- does the returned *state* carry the step that was just taken, rather than a fresh one?

The second question is the sharper of the two, because an observation check alone can be
satisfied by accident whenever a fused reset draws a different key than the test's own
``reset`` call.

Only ``GymnaxEnv`` was covered before, by its own boundary tests. For the other adapters
the invariant was invisible: a fusion that replaces just the boundary observation --
precisely the value the loop stores as ``bootstrap_observation`` -- passed every existing
test of ``BraxAdapter``, ``MujocoPlaygroundAdapter`` and ``ProcessControlEnv``, because
those tests read the returned flags rather than the returned observation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import chex
import gymnax
import jax
import jax.numpy as jnp
import pytest
import rl_envs.brax as brax_module
from rl_components.agent_protocol import AgentStep
from rl_components.env_protocol import EnvSpec
from rl_components.loop import run
from rl_components.timestep import Timestep
from rl_envs.atari_ale import AleAtariConfig, make_atari_adapter
from rl_envs.brax import BraxAdapter, BraxConfig
from rl_envs.frame_stack import FrameStackWrapper
from rl_envs.gymnax_bridge import make_gymnax_env
from rl_envs.mujoco_playground_bridge import MujocoPlaygroundAdapter
from rl_envs.process_control_bridge import ProcessControlEnv, make_process_control_env

RESET_OBSERVATION = -99.0
"""A value no double's ``step`` ever produces, so a fused reset is unmistakable."""


@dataclass(frozen=True)
class Boundary:
    """What one adapter returned from the step that ended an episode.

    Attributes:
        observation: The observation the boundary ``step`` returned.
        reset_observation: What ``reset`` returns, which the above must not equal.
        ended: Whether the step really was a boundary, guarding against a vacuous pass.
        steps_taken: The step count carried by the returned state; ``0`` after a reset.
    """

    observation: jax.Array
    reset_observation: jax.Array
    ended: bool
    steps_taken: int


def _gymnax_boundary() -> Boundary:
    """Real CartPole with a one-step limit, so the first step is already the boundary."""
    raw, params = gymnax.make("CartPole-v1")
    params = params.replace(max_steps_in_episode=1)
    env = make_gymnax_env(raw)
    key = jax.random.key(0)

    reset = env.reset(key, params)
    step = env.step(key, reset.state, jnp.int32(0), params)

    return Boundary(
        observation=step.observation,
        reset_observation=env.reset(key, params).observation,
        ended=bool(step.terminated | step.truncated),
        steps_taken=int(step.state.time),
    )


@dataclass(frozen=True)
class _DoubleState:
    """A state that says how many steps produced it, which a reset cannot fake."""

    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    info: dict[str, jax.Array]
    steps_taken: jax.Array


def _double_reset_state() -> _DoubleState:
    return _DoubleState(
        obs=jnp.full((2,), RESET_OBSERVATION, dtype=jnp.float32),
        reward=jnp.array(0.0, dtype=jnp.float32),
        done=jnp.array(0.0, dtype=jnp.float32),
        info={},
        steps_taken=jnp.array(0, dtype=jnp.int32),
    )


def _double_step_state(previous: _DoubleState) -> _DoubleState:
    steps_taken = previous.steps_taken + 1
    return _DoubleState(
        obs=jnp.full((2,), 1.0, dtype=jnp.float32) * steps_taken.astype(jnp.float32),
        reward=jnp.array(1.0, dtype=jnp.float32),
        done=jnp.array(1.0, dtype=jnp.float32),
        info={},
        steps_taken=steps_taken,
    )


@dataclass(frozen=True)
class _PlaygroundModel:
    actuator_ctrlrange: jax.Array


class _EndingPlaygroundEnv:
    """A playground env that terminates on its first step."""

    action_size = 1
    observation_size = 2

    @property
    def mj_model(self) -> _PlaygroundModel:
        return _PlaygroundModel(jnp.array([[-jnp.inf, jnp.inf]], dtype=jnp.float32))

    def reset(self, rng: jax.Array) -> _DoubleState:
        del rng
        return _double_reset_state()

    def step(self, state: _DoubleState, action: jax.Array) -> _DoubleState:
        del action
        return _double_step_state(state)


def _playground_boundary() -> Boundary:
    env = MujocoPlaygroundAdapter(_EndingPlaygroundEnv())
    key = jax.random.key(0)

    reset = env.reset(key)
    step = env.step(key, reset.state, jnp.zeros((1,), dtype=jnp.float32))

    return Boundary(
        observation=step.observation,
        reset_observation=env.reset(key).observation,
        ended=bool(step.terminated | step.truncated),
        steps_taken=int(step.state.steps_taken),
    )


class _EndingBraxEnv:
    """A Brax env that reports ``done`` on its first step."""

    action_size = 1
    observation_size = 2
    sys: Any = None

    def reset(self, key: chex.PRNGKey) -> _DoubleState:
        del key
        return _double_reset_state()

    def step(self, state: _DoubleState, action: jax.Array) -> _DoubleState:
        del action
        return _double_step_state(state)


def _brax_boundary(monkeypatch: pytest.MonkeyPatch) -> Boundary:
    def make_ending_env(config: BraxConfig):
        return _EndingBraxEnv()

    monkeypatch.setattr(brax_module, "_make_brax_env", make_ending_env)
    env = BraxAdapter(BraxConfig(env_name="fake"))
    key = jax.random.key(0)

    reset = env.reset(key)
    step = env.step(key, reset.state, jnp.zeros((1,), dtype=jnp.float32))

    return Boundary(
        observation=step.observation,
        reset_observation=env.reset(key).observation,
        ended=bool(step.terminated | step.truncated),
        steps_taken=int(cast(_DoubleState, step.state).steps_taken),
    )


def _process_control_env() -> ProcessControlEnv[jax.Array]:
    """A benchmark whose fused ``done`` fires on the first step."""

    def reset_fn(key: chex.PRNGKey) -> tuple[jax.Array, jax.Array]:
        del key
        return jnp.array(0, dtype=jnp.int32), jnp.full((2,), RESET_OBSERVATION, dtype=jnp.float32)

    def step_fn(
        state: jax.Array, action: jax.Array, key: chex.PRNGKey
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        del action, key
        steps_taken = state + 1
        return (
            steps_taken,
            jnp.full((2,), 1.0, dtype=jnp.float32) * steps_taken.astype(jnp.float32),
            jnp.array(1.0, dtype=jnp.float32),
            jnp.array(True),
            {},
        )

    return ProcessControlEnv(reset_fn, step_fn, obs_dim=2, action_dim=1)


def _process_control_boundary() -> Boundary:
    env = _process_control_env()
    key = jax.random.key(0)

    reset = env.reset(key)
    step = env.step(key, reset.state, jnp.zeros((1,), dtype=jnp.float32))

    return Boundary(
        observation=step.observation,
        reset_observation=env.reset(key).observation,
        ended=bool(step.terminated | step.truncated),
        steps_taken=int(step.state),
    )


@dataclass(frozen=True)
class _BootstrapObservationAgent:
    fixed_action: jax.Array | None = None

    def init(self, key: chex.PRNGKey, spec: EnvSpec):
        del key
        if self.fixed_action is not None:
            return self.fixed_action
        return jnp.asarray((75.0,), dtype=jnp.float32)

    def step(self, state: jax.Array, timestep: Timestep[jax.Array], step_index: jax.Array):
        del step_index
        return AgentStep(
            state=state,
            action=state,
            metrics={"seen/bootstrap_observation": timestep.bootstrap_observation},
        )


def test_loop_bootstraps_migrated_truncation_from_terminal_observation() -> None:
    """A migrated equalization time limit bootstraps from its terminal state, not its reset."""
    env = make_process_control_env(
        "equalization_tank",
        episode_intervals=1,
        level_noise_std=0.0,
        diurnal_amplitude=0.0,
        demand_noise_std=0.0,
        drift_scale=0.0,
    )

    def rollout(key: chex.PRNGKey):
        return run(
            _BootstrapObservationAgent(),
            env,
            key,
            steps=2,
            gamma=0.99,
            truncation_policy="bootstrap",
        )

    _, metrics = jax.jit(rollout)(jax.random.key(115))

    assert bool(metrics["loop/truncated"][0])
    assert jnp.array_equal(
        metrics["seen/bootstrap_observation"][1], metrics["env/terminal_observation"][0]
    )


def _frame_stack_boundary() -> Boundary:
    """Stacking must roll the terminal frame in, not refill from a fresh episode."""
    env = FrameStackWrapper(_process_control_env(), n_frames=2)
    key = jax.random.key(0)

    reset = env.reset(key)
    step = env.step(key, reset.state, jnp.zeros((1,), dtype=jnp.float32))

    return Boundary(
        observation=step.observation,
        reset_observation=env.reset(key).observation,
        ended=bool(step.terminated | step.truncated),
        steps_taken=int(step.state.inner_state),
    )


def _ignore_monkeypatch_gymnax(_monkeypatch: pytest.MonkeyPatch):
    return _gymnax_boundary()


def _ignore_monkeypatch_playground(_monkeypatch: pytest.MonkeyPatch):
    return _playground_boundary()


def _ignore_monkeypatch_process_control(_monkeypatch: pytest.MonkeyPatch):
    return _process_control_boundary()


def _ignore_monkeypatch_frame_stack(_monkeypatch: pytest.MonkeyPatch):
    return _frame_stack_boundary()


@pytest.mark.parametrize(
    "build_boundary",
    [
        pytest.param(_ignore_monkeypatch_gymnax, id="GymnaxEnv"),
        pytest.param(_brax_boundary, id="BraxAdapter"),
        pytest.param(_ignore_monkeypatch_playground, id="MujocoPlaygroundAdapter"),
        pytest.param(_ignore_monkeypatch_process_control, id="ProcessControlEnv"),
        pytest.param(_ignore_monkeypatch_frame_stack, id="FrameStackWrapper"),
    ],
)
def test_step_returns_the_terminal_state_not_a_fresh_one(
    build_boundary: Callable[[pytest.MonkeyPatch], Boundary],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = build_boundary(monkeypatch)

    assert boundary.ended, "the case must actually reach a boundary, or it proves nothing"
    assert boundary.steps_taken == 1, "step returned a reset state, so the transition was lost"
    assert not jnp.allclose(boundary.observation, boundary.reset_observation), (
        "step returned the post-reset observation, so the terminal one never reaches the loop"
    )


def test_atari_ale_step_never_resets_at_truncation_boundary() -> None:
    """AtariVectorEnv NEXT_STEP autoreset does not leak into step or double-reset under loop.run."""
    env = make_atari_adapter(
        AleAtariConfig(
            game="Pong",
            frame_skip=4,
            max_episode_frames=8,
            sticky_action_prob=0.0,
        )
    )
    key = jax.random.key(0)
    reset = env.reset(key)
    first_step = env.step(key, reset.state, jnp.asarray(2, dtype=jnp.int32))
    boundary_step = env.step(key, first_step.state, jnp.asarray(2, dtype=jnp.int32))

    assert not bool(first_step.truncated)
    assert bool(boundary_step.truncated)
    assert not jnp.array_equal(boundary_step.observation, reset.observation)

    def rollout(run_key: chex.PRNGKey):
        return run(
            _BootstrapObservationAgent(fixed_action=jnp.asarray(2, dtype=jnp.int32)),
            env,
            run_key,
            steps=4,
            gamma=0.99,
        )

    _, metrics = jax.jit(rollout)(key)

    assert not bool(metrics["loop/truncated"][0])
    assert bool(metrics["loop/truncated"][1])
    assert not bool(metrics["loop/truncated"][2])
    assert jnp.array_equal(metrics["seen/bootstrap_observation"][2], boundary_step.observation)
    assert not jnp.array_equal(metrics["seen/bootstrap_observation"][2], reset.observation)
