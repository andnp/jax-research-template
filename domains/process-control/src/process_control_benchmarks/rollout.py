from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus


class IntervalCarry[HandleT, ScenarioStateT, MetricsT](NamedTuple):
    handle: HandleT
    scenario_state: ScenarioStateT
    reward_sum: jax.Array
    active: jax.Array
    status: StepStatus
    observation: jax.Array
    metrics: MetricsT


class IntervalProposal[HandleT, ScenarioStateT, MetricsT](NamedTuple):
    handle: HandleT
    scenario_state: ScenarioStateT
    observation: jax.Array
    reward: jax.Array
    status: StepStatus
    metrics: MetricsT


def split_step_keys(key: jax.Array) -> tuple[jax.Array, jax.Array]:
    first, second = jax.random.split(key)
    return first, second


def interval_key(root: jax.Array, index: int | jax.Array) -> jax.Array:
    return jax.random.fold_in(root, index)


def commit_interval[HandleT, ScenarioStateT, MetricsT](
    current: IntervalCarry[HandleT, ScenarioStateT, MetricsT],
    proposal: IntervalProposal[HandleT, ScenarioStateT, MetricsT],
):
    valid = current.active & (proposal.status.integration_status == AdvanceStatus.SUCCESS) & ~proposal.status.held_last_good

    def commit(_: None):
        return IntervalCarry(
            proposal.handle,
            proposal.scenario_state,
            current.reward_sum + proposal.reward,
            jnp.asarray(True),
            proposal.status,
            proposal.observation,
            proposal.metrics,
        )

    def hold(_: None):
        def status_leaf(proposed: jax.Array, previous: jax.Array):
            return jnp.where(current.active, proposed, previous)

        status = jax.tree.map(
            status_leaf,
            proposal.status,
            current.status,
        )
        return current._replace(active=jnp.asarray(False), status=status)

    return jax.lax.cond(valid, commit, hold, operand=None)


def scan_intervals[HandleT, ScenarioStateT, MetricsT](
    carry: IntervalCarry[HandleT, ScenarioStateT, MetricsT],
    indices: jax.Array,
    transition: Callable[
        [IntervalCarry[HandleT, ScenarioStateT, MetricsT], jax.Array],
        IntervalProposal[HandleT, ScenarioStateT, MetricsT],
    ],
):
    def interval(current: IntervalCarry[HandleT, ScenarioStateT, MetricsT], index: jax.Array):
        next_carry = commit_interval(current, transition(current, index))
        return next_carry, None

    final, _ = jax.lax.scan(interval, carry, indices)
    return final
