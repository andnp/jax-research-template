"""The one shared training loop: environment interaction and boundary accounting.

``run`` drives an :class:`~rl_components.agent_protocol.AgentProtocol` against an
:class:`~rl_components.env_protocol.EnvProtocol` for a fixed horizon under a single
``jax.lax.scan``. Episode-boundary accounting, the reset, and the bootstrap
coefficient live here and nowhere else.

Indexing contract
-----------------
``step_index`` at scan iteration ``i`` is ``i``. The :class:`Timestep` handed to the
agent at ``i`` closes the transition opened at ``i - 1``. Iteration ``0`` therefore
closes nothing: its ``reward`` and ``discount`` are zero and its ``episode_end`` is
``False``, and an agent guards replay insertion and learning on ``step_index > 0``. A
run of ``N`` iterations yields ``N - 1`` closed transitions, because the action taken
on the final iteration opens a transition that never closes.

Loop metrics use the OTHER indexing, and the two differ by one. A loop metric
recorded at scan index ``i`` describes the environment transition produced by the
action taken at index ``i`` -- that is, the transition the agent will see CLOSED at
``i + 1``. So a run of ``N`` iterations records ``N`` environment transitions in
metrics while the agent observes ``N - 1`` of them closed. Aligning a ``loop/`` metric
with an agent metric from the same scan index compares a transition with the one
before it; mis-aligning them silently is easy, so shift deliberately.

Metric semantics
----------------
``loop/reward``, ``loop/discount``, ``loop/episode_end``, ``loop/terminated`` and
``loop/truncated`` are dense per-step signals.

``loop/episode_return`` and ``loop/episode_length`` are SPARSE IMPULSE signals. They
carry the completed episode's undiscounted return and step count on boundary steps and
are zero on every other step. Averaging them over a window without masking on
``loop/episode_end`` divides an episode's total by the window length and yields a
number with no meaning. When the horizon ends mid-episode the partial return and
length are never emitted as metrics at all; they remain in the returned
:class:`LoopState`.

Reaching ``steps`` mid-episode is neither a termination nor a truncation. It is simply
where data stops: ``episode_end`` is false on that step and the loop does nothing
special. Only the environment's own flags, and the optional ``episode_cutoff``, end an
episode.

``gamma`` is a parameter of this loop and of nothing else. Two sources of truth for the
discount is precisely how the bootstrap bug class this contract exists to fix recurs.

Environment contract gap
------------------------
:class:`~rl_components.env_protocol.EnvProtocol` does not currently state it, but the
pytrees returned by ``reset`` and ``step`` must have identical structure, leaf shapes
and leaf dtypes. The boundary selection merges the two, and mismatched states cannot
be merged; the failure is a loud trace-time error.

Jitting
-------
``run`` is deliberately NOT decorated with ``jit``. ``agent``, ``env``, ``steps``,
``gamma``, ``episode_cutoff``, ``truncation_policy`` and ``env_params`` are static or
closed over, and only ``key`` is traced, so callers wrap it::

    final_state, metrics = jax.jit(
        lambda k: run(agent, env, k, steps=100_000, gamma=0.99)
    )(key)

Seed parallelism composes on top of the same wrapper, ``jax.vmap`` over a batch of
keys, per ADR 004, but only for an environment whose ``reset`` and ``step`` are pure --
gymnax, brax and playground. Under ``vmap`` the boundary predicate is batched, so the
boundary ``lax.cond`` becomes a select and ``env.reset`` really is executed on every step
for every seed; that is why a cheap, always-safe ``reset`` is an adapter obligation.

An environment whose ``reset`` is effectful -- an ordered ``jax.experimental.io_callback``,
i.e. ``python_env_bridge`` and therefore ``atari_ale`` -- cannot be vmapped at all: the
callback inside the ``cond`` raises ``NotImplementedError: IO effect not supported in
vmap-of-cond`` at trace time. Those environments are compatible with ``jax.jit`` only, and
their seeds must be run as separate jitted calls. The failure is loud, so there is no
silent corruption.
"""

from __future__ import annotations

from collections.abc import Callable

import chex
import jax
import jax.numpy as jnp

from rl_components.agent_protocol import AgentProtocol
from rl_components.env_protocol import BoundaryResetProtocol, EnvProtocol, EnvReset, TruncationPolicy
from rl_components.structs import chex_struct
from rl_components.timestep import Timestep, bootstrap_terms

LOOP_METRIC_PREFIX = "loop/"

ENV_METRIC_PREFIX = "env/"
"""Reserved prefix for ``EnvStep.info`` forwarded verbatim from the adapter.

An environment's diagnostics are not the loop's and not the agent's, so they get their own
namespace rather than being dropped. The schema requirement is unchanged and is the
adapter's to keep: every key in ``EnvStep.info`` must be present on every step with the same
leaf shape and dtype, because ``lax.scan`` stacks them. An adapter that varies its info keys
fails loudly at trace time with a pytree mismatch rather than silently losing a metric.
The reset state's info shape must match this step schema; ``run`` infers it by tracing one
step with ``jax.eval_shape`` and zero-initializes the first ``Timestep.info``. Agents receive
the info from the same transition as ``Timestep.reward``.
"""
"""Metric-key namespace reserved for the loop; an agent using it is an error."""


@chex_struct(frozen=True)
class LoopState[EnvStateT, AgentStateT, ObservationT]:
    """The scan carry: everything one loop iteration needs from the previous one.

    Attributes:
        env_state: The environment state to step from, post-reset at a boundary.
        agent_state: The agent state to step from.
        timestep: The view of the environment handed to the agent on the next
            iteration. It closes the transition opened by the previous action.
        episode_length: Steps taken in the current episode so far, int32. Reset to
            zero on a boundary step, so it is a partial count whenever the horizon
            ends mid-episode.
        episode_return: Undiscounted return accumulated in the current episode so far,
            float32. Reset to zero on a boundary step.
        key: PRNG key for the remaining iterations.
    """

    env_state: EnvStateT
    agent_state: AgentStateT
    timestep: Timestep[ObservationT]
    episode_length: jax.Array
    episode_return: jax.Array
    key: chex.PRNGKey


def start[ObsT, EnvStateT, ActT, ParamsT, AgentStateT](
    agent: AgentProtocol[AgentStateT, ObsT, ActT],
    env: EnvProtocol[ObsT, EnvStateT, ActT, ParamsT],
    key: chex.PRNGKey,
    *,
    env_params: ParamsT | None = None,
) -> LoopState[EnvStateT, AgentStateT, ObsT]:
    """The loop state before step ``0``: a fresh agent and a reset environment."""
    spec = env.spec(env_params)

    key, agent_key, initial_reset_key = jax.random.split(key, 3)
    agent_state = agent.init(agent_key, spec)
    reset = env.reset(initial_reset_key, env_params)
    dummy_action = jnp.zeros(spec.action_shape, dtype=spec.action_dtype)
    info_shape = jax.eval_shape(env.step, initial_reset_key, reset.state, dummy_action, env_params).info

    def zero_info(value: jax.ShapeDtypeStruct) -> jax.Array:
        return jnp.zeros(value.shape, value.dtype)

    initial_info = jax.tree_util.tree_map(zero_info, info_shape)
    initial = LoopState(
        env_state=reset.state,
        agent_state=agent_state,
        timestep=Timestep(
            reward=jnp.zeros((), jnp.float32),
            discount=jnp.zeros((), jnp.float32),
            bootstrap_observation=reset.observation,
            episode_end=jnp.zeros((), jnp.bool_),
            observation=reset.observation,
            info=initial_info,
        ),
        episode_length=jnp.zeros((), jnp.int32),
        episode_return=jnp.zeros((), jnp.float32),
        key=key,
    )
    return initial


def advance[ObsT, EnvStateT, ActT, ParamsT, AgentStateT](
    agent: AgentProtocol[AgentStateT, ObsT, ActT],
    env: EnvProtocol[ObsT, EnvStateT, ActT, ParamsT],
    loop_state: LoopState[EnvStateT, AgentStateT, ObsT],
    first_step: int | jax.Array,
    *,
    steps: int,
    gamma: float | jax.Array,
    episode_cutoff: int = -1,
    truncation_policy: TruncationPolicy | None = None,
    env_params: ParamsT | None = None,
) -> tuple[LoopState[EnvStateT, AgentStateT, ObsT], dict[str, jax.Array]]:
    """Continue a run for ``steps`` iterations, numbering them from ``first_step``.

    Advancing a :func:`start` state in pieces, each from where the last ended, gives the same
    states and metrics as one :func:`run` of their total length. Arguments are as for :func:`run`.
    """
    spec = env.spec(env_params)
    policy: TruncationPolicy = spec.truncation_policy if truncation_policy is None else truncation_policy

    boundary_reset: Callable[[chex.PRNGKey, EnvStateT, ParamsT | None], EnvReset[ObsT, EnvStateT]]
    if isinstance(env, BoundaryResetProtocol):
        boundary_reset = env.reset_after_episode
    else:
        def reset_after_boundary(
            reset_key: chex.PRNGKey,
            previous_state: EnvStateT,
            params: ParamsT | None,
        ) -> EnvReset[ObsT, EnvStateT]:
            del previous_state
            return env.reset(reset_key, params)

        boundary_reset = reset_after_boundary

    def _body(
        loop_state: LoopState[EnvStateT, AgentStateT, ObsT],
        step_index: jax.Array,
    ) -> tuple[LoopState[EnvStateT, AgentStateT, ObsT], dict[str, jax.Array]]:
        carry_key, step_key, reset_key = jax.random.split(loop_state.key, 3)

        agent_step = agent.step(loop_state.agent_state, loop_state.timestep, step_index)
        env_step = env.step(step_key, loop_state.env_state, agent_step.action, env_params)

        if episode_cutoff > 0:
            cutoff_reached = loop_state.episode_length + 1 >= episode_cutoff
        else:
            cutoff_reached = jnp.zeros((), jnp.bool_)

        discount, episode_end, is_truncated = bootstrap_terms(
            env_step.terminated,
            env_step.truncated,
            cutoff_reached,
            gamma=gamma,
            truncation_policy=policy,
        )

        def _on_boundary() -> tuple[ObsT, EnvStateT]:
            fresh = boundary_reset(reset_key, env_step.state, env_params)
            return fresh.observation, fresh.state

        def _on_continuation() -> tuple[ObsT, EnvStateT]:
            return env_step.observation, env_step.state

        observation, env_state = jax.lax.cond(episode_end, _on_boundary, _on_continuation)

        reward = jnp.asarray(env_step.reward, jnp.float32)
        next_timestep = Timestep(
            reward=reward,
            discount=discount,
            bootstrap_observation=env_step.observation,
            episode_end=episode_end,
            observation=observation,
            info=env_step.info,
        )

        completed_length = (loop_state.episode_length + 1).astype(jnp.int32)
        completed_return = loop_state.episode_return + reward

        next_state = LoopState(
            env_state=env_state,
            agent_state=agent_step.state,
            timestep=next_timestep,
            episode_length=jnp.where(episode_end, jnp.zeros((), jnp.int32), completed_length),
            episode_return=jnp.where(episode_end, jnp.zeros((), jnp.float32), completed_return),
            key=carry_key,
        )

        metrics = dict(agent_step.metrics)
        for metric_key in metrics:
            for reserved in (LOOP_METRIC_PREFIX, ENV_METRIC_PREFIX):
                if metric_key.startswith(reserved):
                    raise ValueError(
                        f"agent metric {metric_key!r} collides with the reserved {reserved!r} namespace"
                    )
        terminated = jnp.asarray(env_step.terminated, jnp.bool_)
        metrics["loop/reward"] = reward
        metrics["loop/discount"] = discount
        metrics["loop/episode_end"] = episode_end
        metrics["loop/terminated"] = terminated
        metrics["loop/truncated"] = is_truncated
        metrics["loop/episode_return"] = jnp.where(episode_end, completed_return, jnp.zeros((), jnp.float32))
        metrics["loop/episode_length"] = jnp.where(episode_end, completed_length, jnp.zeros((), jnp.int32))
        for info_key, info_value in env_step.info.items():
            metrics[f"{ENV_METRIC_PREFIX}{info_key}"] = jnp.asarray(info_value)
        return next_state, metrics

    step_indices = jnp.asarray(first_step, jnp.int32) + jnp.arange(steps, dtype=jnp.int32)
    return jax.lax.scan(_body, loop_state, step_indices)


def run[ObsT, EnvStateT, ActT, ParamsT, AgentStateT](
    agent: AgentProtocol[AgentStateT, ObsT, ActT],
    env: EnvProtocol[ObsT, EnvStateT, ActT, ParamsT],
    key: chex.PRNGKey,
    *,
    steps: int,
    gamma: float | jax.Array,
    episode_cutoff: int = -1,
    truncation_policy: TruncationPolicy | None = None,
    env_params: ParamsT | None = None,
) -> tuple[LoopState[EnvStateT, AgentStateT, ObsT], dict[str, jax.Array]]:
    """Drive one agent through one environment for a fixed horizon.

    Args:
        agent: The agent to drive. A static Python object, closed over by the scan
            body rather than passed as a traced value.
        env: The environment to drive it through. Also static.
        key: PRNG key. The only traced argument.
        steps: Number of scan iterations. The agent closes ``steps - 1`` transitions.
        gamma: Discount factor, used as the bootstrap coefficient wherever the
            bootstrap survives. This is its only home.
        episode_cutoff: Loop-imposed episode length limit, reported as a truncation.
            Any value ``<= 0`` disables it. A static Python int, so the branch on it
            resolves at trace time.
        truncation_policy: Overrides the environment spec's own policy. ``None``
            defers to ``env.spec(env_params).truncation_policy``.
        env_params: Environment parameters, forwarded to every ``env`` call.

    Returns:
        The final :class:`LoopState` and the scan-stacked metrics, whose leaves each
        have leading axis ``steps``. Metric keys beginning ``loop/`` are the loop's;
        the rest are the agent's.

    Raises:
        ValueError: If the resolved truncation policy is neither ``"bootstrap"`` nor
            ``"terminate"``, or if an agent metric key begins with ``loop/``.
    """
    initial = start(agent, env, key, env_params=env_params)
    return advance(
        agent,
        env,
        initial,
        0,
        steps=steps,
        gamma=gamma,
        episode_cutoff=episode_cutoff,
        truncation_policy=truncation_policy,
        env_params=env_params,
    )
