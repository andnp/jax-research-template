import jax
import jax.numpy as jnp
from process_control.flowsheet import Port
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle, Params
from process_control_benchmarks.combined_np.environment import (
    CombinedNPScenarioState,
    make_combined_np_environment,
)
from process_control_benchmarks.combined_np.scenario import CombinedNPScenarioParams
from process_control_benchmarks.environment import EnvParams, EnvState

type CombinedNPParams = EnvParams[Params, CombinedNPScenarioParams]
type CombinedNPState = EnvState[Handle, CombinedNPScenarioState]


def test_combined_np_compiled_rollout_keeps_recycles_inside_flowsheet() -> None:
    """Batch a short compiled rollout and verify both recycle connections.

    The internal recycle and return sludge remain source edges in the graph
    while JIT, vmap, and scan advance multiple plants.
    """
    environment = make_combined_np_environment()
    sources = environment.model.flowsheet.sources
    assert sources[Port("anaerobic_mixer", "return_sludge")] == Port("sludge_split", "return_sludge")
    assert sources[Port("anoxic_mixer", "internal_recycle")] == Port("recycle_split", "internal_recycle")

    params = environment.default_params()
    action = jnp.asarray((0.5, 0.5, 0.25, 0.25))
    keys = jax.random.split(jax.random.PRNGKey(10), 2)

    def rollout(reset_key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        observation, state = environment.reset(reset_key, params)

        def step(
            carry: tuple[CombinedNPState, jax.Array], key: jax.Array
        ) -> tuple[tuple[CombinedNPState, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
            current_state, _current_observation = carry
            next_observation, next_state, reward, _done, info = environment.step(key, current_state, action, params)
            return (next_state, next_observation), (next_observation, reward, info["integration_status"])

        (final_state, _), (observations, rewards, statuses) = jax.lax.scan(
            step, (state, observation), jax.random.split(reset_key, 3)
        )
        return observations, rewards, statuses, final_state.scenario_state.step_count

    observations, rewards, statuses, step_counts = jax.jit(jax.vmap(rollout))(keys)

    assert observations.shape == (2, 3, 9)
    assert rewards.shape == (2, 3)
    assert jnp.all(jnp.isfinite(observations))
    assert jnp.all(jnp.isfinite(rewards))
    assert jnp.all(statuses == AdvanceStatus.SUCCESS)
    assert jnp.all(step_counts == 3 * environment.config.decision_intervals)
