"""Continuous-action SAC with a replayed constraint-cost critic."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import cast

import chex
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from flax.typing import VariableDict
from research_runner.config import traced
from rl_components.agent_protocol import AgentStep
from rl_components.buffers import ReplayBuffer, ReplayBufferState
from rl_components.continuous_actions import continuous_action_dim
from rl_components.env_protocol import EnvSpec
from rl_components.optim import with_hyperparams
from rl_components.replay_agent import ReplayAgentState, init_replay_agent_state, replay_agent_step
from rl_components.structs import chex_struct
from rl_components.timestep import Timestep
from rl_networks.networks import Critic

from rl_agents.sac import (
    Actor,
    SACAgent,
    SACConfig,
    SACHypers,
    _critic_apply,
    _ensemble_q,
    _networks,
    sac_alpha_loss,
    sac_critic_loss,
)


@chex_struct(frozen=True, kw_only=True)
class SACLagrangianConfig:
    sac: SACConfig = SACConfig()
    constraint_budget_per_step: float = traced(0.0)
    cost_average_horizon_steps: float = traced(100.0)
    lambda_learning_rate: float | None = None

    def build(self) -> SACLagrangianAgent:
        return SACLagrangianAgent(self)


@chex_struct(frozen=True)
class LagrangianReplayState:
    transitions: ReplayBufferState
    costs: jax.Array

    @property
    def count(self) -> jax.Array:
        return self.transitions.count


@chex_struct(frozen=True)
class SACLagrangianState:
    actor_state: TrainState
    reward_critic_state: TrainState
    reward_target_params: VariableDict
    cost_critic_state: TrainState
    cost_target_params: VariableDict
    alpha_state: TrainState
    lambda_state: TrainState
    target_entropy: jax.Array
    running_average_cost: jax.Array
    budget_per_step: jax.Array
    hypers: SACHypers


def lagrangian_actor_loss(
    actor_params: VariableDict,
    reward_critic_params: VariableDict,
    cost_critic_params: VariableDict,
    observations: jax.Array,
    alpha: jax.Array,
    lagrange_multiplier: jax.Array,
    key: chex.PRNGKey,
    *,
    actor: Actor,
    critic: Critic,
) -> jax.Array:
    """Score sampled actions by entropy, reward value, and constraint cost."""
    _, sample_key = jax.random.split(key)
    actions, log_probs = jax.vmap(actor.sample, in_axes=(None, 0, 0))(
        actor_params, observations, jax.random.split(sample_key, observations.shape[0])
    )
    reward_q = jnp.min(_ensemble_q(critic, reward_critic_params, observations, actions), axis=0)
    cost_q = pessimistic_cost_value(_ensemble_q(critic, cost_critic_params, observations, actions))
    return jnp.mean(alpha * log_probs - reward_q + lagrange_multiplier * cost_q)


def pessimistic_cost_value(ensemble_values: jax.Array) -> jax.Array:
    """Use the largest twin estimate for a constraint cost."""
    return jnp.max(ensemble_values, axis=0)


def constraint_critic_target(
    costs: jax.Array, discounts: jax.Array, next_cost_values: jax.Array
) -> jax.Array:
    """Bootstrap constraint costs from the pessimistic twin estimate."""
    return costs + discounts * pessimistic_cost_value(next_cost_values)


def update_running_average_cost(average: jax.Array, cost: jax.Array, horizon_steps: float) -> jax.Array:
    """Update the dual signal with the configured averaging horizon."""
    return average + (1.0 / horizon_steps) * (cost - average)


def constraint_critic_loss(
    critic_params: VariableDict,
    actor_params: VariableDict,
    target_params: VariableDict,
    observations: jax.Array,
    actions: jax.Array,
    costs: jax.Array,
    next_observations: jax.Array,
    discounts: jax.Array,
    key: chex.PRNGKey,
    *,
    actor: Actor,
    critic: Critic,
) -> jax.Array:
    """Fit twin cost critics to the undiscounted per-step constraint signal."""
    next_actions, _ = jax.vmap(actor.sample, in_axes=(None, 0, 0))(
        actor_params, next_observations, jax.random.split(key, observations.shape[0])
    )
    next_cost_values = _ensemble_q(critic, target_params, next_observations, next_actions)
    target = constraint_critic_target(costs, discounts, next_cost_values)

    def member_loss(params: VariableDict) -> jax.Array:
        predicted = _critic_apply(critic, params, observations, actions)
        return jnp.mean(jnp.square(predicted - jax.lax.stop_gradient(target)))

    return jnp.mean(jax.vmap(member_loss)(critic_params))


def dual_loss(log_multiplier: jax.Array, average_cost: jax.Array, budget: jax.Array) -> jax.Array:
    """Minimize the negative dual objective so λ ascends above its cost budget."""
    return -jax.nn.softplus(log_multiplier) * (average_cost - budget)


def _polyak_average(old: jax.Array, new: jax.Array, tau: jax.Array) -> jax.Array:
    return old * (1.0 - tau) + new * tau


class SACLagrangianAgent:
    INIT_SWEPT_FIELDS = ("alpha", "target_entropy")
    REPORTED_METRICS = (
        "critic_loss",
        "cost_critic_loss",
        "actor_loss",
        "alpha_loss",
        "alpha",
        "lambda",
        "running_average_cost",
        "cost_q",
    )

    def __init__(self, config: SACLagrangianConfig) -> None:
        self.config = config
        self.sac = SACAgent(config.sac)

    def init(self, key: chex.PRNGKey, spec: EnvSpec) -> ReplayAgentState[SACLagrangianState, LagrangianReplayState]:
        sac_state = self.sac.init(key, spec)
        sac = sac_state.algorithm_state
        action_dim = continuous_action_dim(spec)
        _, critic = _networks(action_dim)
        cost_key = jax.random.fold_in(key, 1)
        zero_obs = jnp.zeros(spec.observation_shape, spec.observation_dtype)
        zero_action = jnp.zeros(spec.action_shape, spec.action_dtype)
        cost_params = jax.vmap(critic.init, in_axes=(0, None, None))(
            jax.random.split(cost_key, 2), zero_obs, zero_action
        )
        learning_rate = jnp.asarray(self.config.sac.learning_rate, jnp.float32)
        lambda_rate = learning_rate if self.config.lambda_learning_rate is None else jnp.asarray(
            self.config.lambda_learning_rate, jnp.float32
        )
        buffer = ReplayBuffer(
            capacity=self.config.sac.buffer_size,
            obs_shape=spec.observation_shape,
            action_shape=spec.action_shape,
            action_dtype=spec.action_dtype,
            obs_dtype=spec.observation_dtype,
        )
        algorithm_state = SACLagrangianState(
            actor_state=sac.actor_state,
            reward_critic_state=sac.critic_state,
            reward_target_params=sac.critic_target_params,
            cost_critic_state=TrainState.create(
                apply_fn=critic.apply,
                params=cost_params,
                tx=optax.inject_hyperparams(optax.adam)(learning_rate=learning_rate),
            ),
            cost_target_params=cost_params,
            alpha_state=sac.alpha_state,
            lambda_state=TrainState.create(
                apply_fn=None,
                params={"log_lambda": jnp.zeros((), jnp.float32)},
                tx=optax.inject_hyperparams(optax.adam)(learning_rate=lambda_rate),
            ),
            target_entropy=sac.target_entropy,
            running_average_cost=jnp.zeros((), jnp.float32),
            budget_per_step=jnp.asarray(self.config.constraint_budget_per_step, jnp.float32),
            hypers=sac.hypers,
        )
        replay = LagrangianReplayState(
            transitions=buffer.init(), costs=jnp.zeros((buffer.capacity,), jnp.float32)
        )
        return init_replay_agent_state(algorithm_state, replay, sac_state.key, spec)

    def step(
        self,
        state: ReplayAgentState[SACLagrangianState, LagrangianReplayState],
        timestep: Timestep[jax.Array],
        step_index: jax.Array,
    ) -> AgentStep[ReplayAgentState[SACLagrangianState, LagrangianReplayState], jax.Array]:
        algorithm = state.algorithm_state
        action_dim = state.last_action.shape[0]
        actor, _ = _networks(action_dim)
        buffer = ReplayBuffer.from_state(state.replay_state.transitions)
        carry_key, learn_key, action_key = jax.random.split(state.key, 3)

        def close_transition(
            replay: LagrangianReplayState,
            last_obs: jax.Array,
            last_action: jax.Array,
            current: Timestep[jax.Array],
        ) -> LagrangianReplayState:
            index = replay.transitions.pointer
            transitions = buffer.add(
                replay.transitions,
                last_obs[None],
                last_action[None],
                current.reward[None],
                current.bootstrap_observation[None],
                current.discount[None],
            )
            costs = replay.costs.at[index].set(jnp.asarray(current.info["constraint_cost"], jnp.float32))
            return LagrangianReplayState(transitions=transitions, costs=costs)

        def learn(
            learner: SACLagrangianState,
            replay: LagrangianReplayState,
            keys: tuple[jax.Array, ...],
        ) -> tuple[SACLagrangianState, LagrangianReplayState, dict[str, jax.Array]]:
            updated, metrics = self._learn(learner, replay, buffer, keys[0], action_dim)
            return updated, replay, metrics

        def select_action(
            learner: SACLagrangianState,
            observation: jax.Array,
            _step_index: jax.Array,
            keys: tuple[jax.Array, ...],
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            action = actor.sample(learner.actor_state.params, observation, keys[0])[0].astype(state.last_action.dtype)
            return action, {}

        def update_dual(learner: SACLagrangianState, _step: jax.Array, _did_learn: jax.Array) -> SACLagrangianState:
            has_transition = step_index > 0
            cost = jnp.asarray(timestep.info["constraint_cost"], jnp.float32)
            average = jnp.where(
                has_transition,
                update_running_average_cost(
                    learner.running_average_cost, cost, self.config.cost_average_horizon_steps
                ),
                learner.running_average_cost,
            )
            log_lambda = cast(jax.Array, learner.lambda_state.params["log_lambda"])
            def ascend(_: None) -> TrainState:
                loss, grads = jax.value_and_grad(dual_loss)(log_lambda, average, learner.budget_per_step)
                del loss
                return learner.lambda_state.apply_gradients(grads={"log_lambda": grads})

            def keep(_: None) -> TrainState:
                return learner.lambda_state

            lambda_state = jax.lax.cond(has_transition, ascend, keep, operand=None)
            return replace(
                learner,
                lambda_state=lambda_state,
                running_average_cost=average,
            )

        lambda_value = jax.nn.softplus(cast(jax.Array, algorithm.lambda_state.params["log_lambda"]))
        return replay_agent_step(
            state,
            timestep,
            step_index,
            carry_key=carry_key,
            learn_keys=(learn_key,),
            action_keys=(action_key,),
            learning_starts=algorithm.hypers.LEARNING_STARTS,
            train_frequency=algorithm.hypers.TRAIN_FREQUENCY,
            warmup_steps=algorithm.hypers.LEARNING_STARTS,
            close_transition=close_transition,
            learn=learn,
            select_action=select_action,
            metrics_when_not_learning={
                "alpha": jnp.exp(cast(jax.Array, algorithm.alpha_state.params["log_alpha"])[0]),
                "lambda": lambda_value,
                "running_average_cost": algorithm.running_average_cost,
                "cost_q": jnp.zeros((), jnp.float32),
            },
            after_learn=update_dual,
        )

    def _learn(
        self,
        learner: SACLagrangianState,
        replay: LagrangianReplayState,
        buffer: ReplayBuffer,
        key: chex.PRNGKey,
        action_dim: int,
    ) -> tuple[SACLagrangianState, dict[str, jax.Array]]:
        actor, critic = _networks(action_dim)
        sample_key, reward_key, cost_key, actor_key, alpha_key, cost_q_key = jax.random.split(key, 6)
        observations, actions, rewards, next_observations, discounts = buffer.sample(
            replay.transitions, sample_key, self.config.sac.batch_size
        )
        indices = jax.random.randint(sample_key, (self.config.sac.batch_size,), 0, replay.transitions.count)
        costs = replay.costs[indices]
        alpha = jnp.exp(cast(jax.Array, learner.alpha_state.params["log_alpha"])[0])
        multiplier = jax.nn.softplus(cast(jax.Array, learner.lambda_state.params["log_lambda"]))
        reward_critic_state = with_hyperparams(learner.reward_critic_state, learning_rate=learner.hypers.LEARNING_RATE)
        reward_loss, reward_grads = jax.value_and_grad(partial(sac_critic_loss, actor=actor, critic=critic))(
            reward_critic_state.params,
            learner.actor_state.params,
            learner.reward_target_params,
            observations,
            actions,
            rewards,
            next_observations,
            discounts,
            alpha,
            reward_key,
        )
        reward_critic_state = reward_critic_state.apply_gradients(grads=reward_grads)
        cost_critic_state = with_hyperparams(learner.cost_critic_state, learning_rate=learner.hypers.LEARNING_RATE)
        cost_loss, cost_grads = jax.value_and_grad(partial(constraint_critic_loss, actor=actor, critic=critic))(
            cost_critic_state.params,
            learner.actor_state.params,
            learner.cost_target_params,
            observations,
            actions,
            costs,
            next_observations,
            discounts,
            cost_key,
        )
        cost_critic_state = cost_critic_state.apply_gradients(grads=cost_grads)
        actor_state = with_hyperparams(learner.actor_state, learning_rate=learner.hypers.LEARNING_RATE)
        actor_loss, actor_grads = jax.value_and_grad(
            partial(lagrangian_actor_loss, critic=critic)
        )(
            actor_state.params,
            reward_critic_state.params,
            cost_critic_state.params,
            observations,
            alpha,
            multiplier,
            actor_key,
            actor=actor,
        )
        actor_state = actor_state.apply_gradients(grads=actor_grads)
        alpha_state = with_hyperparams(learner.alpha_state, learning_rate=learner.hypers.LEARNING_RATE)
        _, alpha_sample_key = jax.random.split(alpha_key)
        alpha_loss, alpha_grads = jax.value_and_grad(partial(sac_alpha_loss, actor=actor))(
            alpha_state.params,
            actor_state.params,
            observations,
            learner.target_entropy,
            alpha_sample_key,
        )
        alpha_state = alpha_state.apply_gradients(grads=alpha_grads)
        cost_q_actions, _ = jax.vmap(actor.sample, in_axes=(None, 0, 0))(
            actor_state.params, observations, jax.random.split(cost_q_key, observations.shape[0])
        )
        cost_q = jnp.mean(
            pessimistic_cost_value(
                _ensemble_q(critic, cost_critic_state.params, observations, cost_q_actions)
            )
        )
        updated = replace(
            learner,
            actor_state=actor_state,
            reward_critic_state=reward_critic_state,
            reward_target_params=jax.tree.map(
                partial(_polyak_average, tau=learner.hypers.TAU),
                learner.reward_target_params,
                reward_critic_state.params,
            ),
            cost_critic_state=cost_critic_state,
            cost_target_params=jax.tree.map(
                partial(_polyak_average, tau=learner.hypers.TAU),
                learner.cost_target_params,
                cost_critic_state.params,
            ),
            alpha_state=alpha_state,
        )
        return updated, {
            "critic_loss": reward_loss.astype(jnp.float32),
            "cost_critic_loss": cost_loss.astype(jnp.float32),
            "actor_loss": actor_loss.astype(jnp.float32),
            "alpha_loss": alpha_loss.astype(jnp.float32),
            "alpha": jnp.exp(cast(jax.Array, alpha_state.params["log_alpha"])[0]).astype(jnp.float32),
            "lambda": multiplier.astype(jnp.float32),
            "running_average_cost": learner.running_average_cost,
            "cost_q": cost_q.astype(jnp.float32),
        }
