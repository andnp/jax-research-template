import jax
import jax.numpy as jnp
from flax.typing import VariableDict
from rl_agents.sac import Actor, sac_actor_loss
from rl_agents.sac_lagrangian import (
    constraint_critic_target,
    dual_loss,
    lagrangian_actor_loss,
    pessimistic_cost_value,
    update_running_average_cost,
)
from rl_networks.networks import Critic


def test_zero_multiplier_matches_sac_actor_loss_and_gradient() -> None:
    """A zero constraint multiplier leaves SAC's actor objective unchanged."""
    actor = Actor(action_dim=1)
    critic = Critic()
    observations = jnp.asarray([[0.2, 0.4], [0.8, -0.3]], jnp.float32)
    actions = jnp.zeros((2, 1), jnp.float32)
    actor_params = actor.init(jax.random.key(0), observations[0])
    critic_params = jax.vmap(critic.init, in_axes=(0, None, None))(
        jax.random.split(jax.random.key(1), 2), observations[0], actions[0]
    )
    key = jax.random.key(2)

    def sac_loss(params: VariableDict) -> jax.Array:
        return sac_actor_loss(params, critic_params, observations, jnp.asarray(0.2), key, actor=actor, critic=critic)

    def constrained_loss(params: VariableDict) -> jax.Array:
        return lagrangian_actor_loss(
            params,
            critic_params,
            critic_params,
            observations,
            jnp.asarray(0.2),
            jnp.asarray(0.0),
            key,
            actor=actor,
            critic=critic,
        )

    assert jnp.allclose(sac_loss(actor_params), constrained_loss(actor_params))
    sac_grad = jax.grad(sac_loss)(actor_params)
    constrained_grad = jax.grad(constrained_loss)(actor_params)
    assert all(
        jnp.allclose(left, right)
        for left, right in zip(jax.tree.leaves(sac_grad), jax.tree.leaves(constrained_grad), strict=True)
    )


def test_dual_gradient_moves_multiplier_toward_the_cost_budget() -> None:
    """Dual descent raises λ above budget and lowers it below budget."""
    log_multiplier = jnp.asarray(0.0)
    budget = jnp.asarray(0.25)
    learning_rate = 0.1

    def updated_lambda(average_cost: float) -> jax.Array:
        gradient = jax.grad(dual_loss)(log_multiplier, jnp.asarray(average_cost), budget)
        return jax.nn.softplus(log_multiplier - learning_rate * gradient)

    initial = jax.nn.softplus(log_multiplier)
    assert updated_lambda(0.5) > initial
    assert updated_lambda(0.0) < initial


def test_cost_critic_target_uses_the_larger_twin_estimate() -> None:
    """The cost bootstrap uses the pessimistic twin estimate and respects terminal discounts."""
    twin_values = jnp.asarray([[2.0, 4.0], [5.0, 8.0]])
    assert jnp.array_equal(pessimistic_cost_value(twin_values), jnp.asarray([5.0, 8.0]))
    target = constraint_critic_target(
        costs=jnp.asarray([0.5, 1.0]),
        discounts=jnp.asarray([0.9, 0.0]),
        next_cost_values=twin_values,
    )
    assert jnp.allclose(target, jnp.asarray([5.0, 1.0]))


def test_running_average_cost_ema_uses_inverse_horizon_weight() -> None:
    """The dual signal assigns one horizon fraction to the current cost."""
    horizon_steps = 100.0
    average = update_running_average_cost(jnp.asarray(2.0), jnp.asarray(10.0), horizon_steps)
    assert jnp.allclose(average, 2.0 + (1.0 / horizon_steps) * (10.0 - 2.0))
