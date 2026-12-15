"""Short qualitative tests for Combined N+P actions and rewards."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import pytest
from process_control.model import Handle, Params
from process_control_benchmarks.combined_np.environment import (
    CombinedNPEnvironment,
    CombinedNPScenarioState,
    make_combined_np_environment,
)
from process_control_benchmarks.combined_np.scenario import CombinedNPScenarioParams
from process_control_benchmarks.environment import EnvParams, EnvState


@dataclass(frozen=True)
class _Case:
    environment: CombinedNPEnvironment
    params: EnvParams[Params, CombinedNPScenarioParams]
    state: EnvState[Handle, CombinedNPScenarioState]


@pytest.fixture(scope="module")
def _case() -> _Case:
    environment = make_combined_np_environment()
    params = environment.default_params()
    _, state = environment.reset(jax.random.PRNGKey(0), params)
    return _Case(environment, params, state)


class TestCombinedNPBehavior:
    def test_carbon_addition_increases_anaerobic_phosphate_release(self, _case: _Case) -> None:
        """External carbon increases anaerobic phosphate release.

        Compare otherwise identical six-hour rollouts with and without carbon.
        """
        keys = jax.random.split(jax.random.PRNGKey(4), 300)

        def final_anaerobic_phosphate(carbon_action: float) -> jax.Array:
            action = jnp.asarray((0.5, 0.5, 0.0, carbon_action))

            def transition(
                state: EnvState[Handle, CombinedNPScenarioState], key: jax.Array
            ) -> tuple[EnvState[Handle, CombinedNPScenarioState], jax.Array]:
                _observation, next_state, _reward, _done, info = _case.environment.step(
                    key, state, action, _case.params
                )
                return next_state, info["po4_anaerobic"]

            def rollout(state: EnvState[Handle, CombinedNPScenarioState]):
                return jax.lax.scan(transition, state, keys)

            _state, phosphate = jax.jit(rollout)(_case.state)
            return phosphate[-1]

        no_carbon = final_anaerobic_phosphate(0.0)
        maximum_carbon = final_anaerobic_phosphate(1.0)

        assert jnp.isfinite(no_carbon)
        assert jnp.isfinite(maximum_carbon)
        assert maximum_carbon > no_carbon

    def test_ferric_dose_reduces_effluent_phosphate(self, _case: _Case) -> None:
        """A direct ferric dose lowers soluble phosphate.

        The ideal effluent sensor reports the reduction in the same interval.
        """
        _, _, _, _, no_iron = _case.environment.step(
            jax.random.PRNGKey(1), _case.state, jnp.zeros(4), _case.params
        )
        observation, _, reward, done, with_iron = _case.environment.step(
            jax.random.PRNGKey(1), _case.state, jnp.asarray((0.5, 0.5, 1.0, 0.5)), _case.params
        )

        assert observation.shape == (9,)
        assert bool(jnp.all(jnp.isfinite(observation)))
        assert bool(jnp.all(observation >= 0.0) & jnp.all(observation <= 1.0))
        assert bool(jnp.isfinite(reward))
        assert not bool(done)
        assert int(with_iron["integration_status"]) == 0
        assert float(with_iron["po4_eff_ideal"]) < float(no_iron["po4_eff_ideal"])

    def test_energy_cost_increases_with_aeration_and_recycle(self, _case: _Case) -> None:
        """More aeration and recycle increase energy cost.

        Disable compliance fines to isolate the energy contribution to reward.
        """
        constants = {
            **_case.params.constants,
            "fine_po4_kg": jnp.asarray(0.0),
            "fine_nh4_kg": jnp.asarray(0.0),
            "fine_no3_kg": jnp.asarray(0.0),
        }
        params = replace(_case.params, constants=constants)
        _, _, low_reward, _, _ = _case.environment.step(
            jax.random.PRNGKey(3), _case.state, jnp.zeros(4), params
        )
        _, _, high_reward, _, _ = _case.environment.step(
            jax.random.PRNGKey(3), _case.state, jnp.asarray((1.0, 1.0, 0.0, 0.0)), params
        )

        assert float(high_reward) < float(low_reward)
