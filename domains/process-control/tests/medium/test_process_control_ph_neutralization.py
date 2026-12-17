import jax
import jax.numpy as jnp
from process_control.model import Handle
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.ph_neutralization.environment import make_ph_neutralization_environment
from process_control_benchmarks.ph_neutralization.scenario import PhScenarioState


def test_jitted_batched_scan_runs_bound_pH_environments() -> None:
    """
    Run independent bound pH plants through a compiled batched interval scan.
    """
    environment = make_ph_neutralization_environment()
    params = environment.default_params()

    def reset(key: jax.Array):
        return environment.reset(key, params)

    reset_keys = jax.random.split(jax.random.PRNGKey(10), 4)
    observations, states = jax.jit(jax.vmap(reset))(reset_keys)
    actions = jnp.asarray(((0.4, 0.1), (0.6, 0.2), (0.8, 0.3), (1.0, 0.4)))
    step_keys = jax.random.split(jax.random.PRNGKey(11), 12 * 4).reshape((12, 4, 2))

    def transition(states: EnvState[Handle, PhScenarioState], keys: jax.Array):
        result = jax.vmap(environment.step, in_axes=(0, 0, 0, None))(keys, states, actions, params)
        next_observations, next_states, rewards, dones, _infos = result
        return next_states, (next_observations, rewards, dones)

    def scan_batch(initial: EnvState[Handle, PhScenarioState], keys: jax.Array):
        return jax.lax.scan(transition, initial, keys)

    final_states, (trace, rewards, dones) = jax.jit(scan_batch)(states, step_keys)

    assert observations.shape == (4, 5)
    assert trace.shape == (12, 4, 5)
    assert rewards.shape == dones.shape == (12, 4)
    assert jnp.all(jnp.isfinite(trace)) and jnp.all(jnp.isfinite(rewards))
    assert not jnp.any(dones)
    assert jnp.all(final_states.scenario_state.step_count == 12)
