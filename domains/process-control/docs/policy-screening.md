# Policy screening example

This example compares two illustrative controllers on the equalization-tank
benchmark across two joint parameter vectors, two operating regimes, and two
matched scenario seeds. A fixed 75 m³/h outlet request competes with level
feedback. Only the mean inflow changes between regimes. Both use the same reward
target. Each rollout lasts four steps, so any episode ending early signals failure.

```python
from dataclasses import replace

import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import Handle
from process_control.sysid.parameter_space import ParameterCoordinate, ParameterSpace
from process_control_benchmarks.environment import EnvState
from process_control_benchmarks.equalization_tank import EqualizationScenarioState, make_equalization_environment
from process_control_benchmarks.screening import (
    RolloutScore,
    ScreeningDesign,
    has_rank_reversal,
    reversing_models,
    screen_policies,
    summarize_regime,
)

environment = make_equalization_environment()
defaults = environment.default_params()
flows = {"low": 65.0, "high": 85.0}
space = ParameterSpace(
    (
        ParameterCoordinate("pump_ramp_rate", ".instruments['pump'].ramp_rate", 70.0, 130.0),
        ParameterCoordinate("level_noise_std", ".instruments['level'].noise_std", 0.0, 0.05),
    ),
    defaults.model_params,
)
base_vector = space.encode(defaults.model_params)
vectors = jnp.stack((base_vector * jnp.asarray((0.9, 1.2)), base_vector * jnp.asarray((1.1, 0.8))))
design = ScreeningDesign(vectors, ("low", "high"), (17, 29))

@jax.jit
def run(vector: jax.Array, key: jax.Array, flow: jax.Array, gain: jax.Array):
    model_params = space.decode(defaults.model_params, vector)
    scenario_params = replace(defaults.scenario_params, mean_flow=flow)
    params = replace(defaults, model_params=model_params, scenario_params=scenario_params)
    reset_key = jax.random.fold_in(key, 0)
    step_keys = jax.random.split(jax.random.fold_in(key, 1), 4)
    observation, state = environment.reset(reset_key, params)

    def step(carry: tuple[jax.Array, EnvState[Handle, EqualizationScenarioState]], step_key: jax.Array):
        observation, state = carry
        level_error = observation[0] - 0.5
        action = jnp.asarray((jnp.clip(75.0 + gain * level_error, 0.0, 150.0),))
        next_observation, next_state, reward, done, info = environment.step(
            step_key, state, action, params
        )
        failed = done | info["held_last_good"] | (
            info["integration_status"] != AdvanceStatus.SUCCESS
        )
        return (next_observation, next_state), (reward, info["overflow_flow"], failed)

    _, outputs = jax.lax.scan(step, (observation, state), step_keys)
    rewards, overflow, failed = outputs
    return rewards.sum(), overflow.max(), jnp.any(failed)


def make_policy(gain: float):
    def rollout(regime: str, vector: jax.Array, key: jax.Array) -> RolloutScore:
        total, peak, failed = run(vector, key, jnp.asarray(flows[regime]), jnp.asarray(gain))
        return RolloutScore(total, failed.astype(jnp.int32), {"peak_overflow_flow": peak})

    return rollout

screened = screen_policies(
    design,
    incumbent=make_policy(0.0),
    candidate=make_policy(30.0),
)
summaries = {regime: summarize_regime(scores) for regime, scores in screened.items()}
for regime, summary in summaries.items():
    print(regime, summary)
    print("Winner varies across models", has_rank_reversal(summary.model_deltas))
print("Model rows with different winners across regimes", reversing_models(summaries))
```

`near_optimal_parameters(...).vectors` can supply the model rows, preserving the
coordinate order in its `ParameterSpace`. Treat those rows as an empirical joint
set. Do not sample coordinates independently or call the rows a posterior.
Metrics such as peak overflow are reported diagnostics. They are not automatic
hard constraints unless the screening protocol explicitly filters on them.

Higher returns are better. A positive delta favors the candidate. A model needs
valid results on every seed to enter the regime average and win fraction. A tie
counts in the denominator. An incomplete row appears as `None` and is excluded.
Keep the design alongside `screened` to trace each comparison to its vector and
seed. If coverage differs, compare the same complete rows before attributing a
change in average return to the regime.
