"""Domain randomization for continuing runs: traced parameters drawn once per run, then drifting slowly every step."""

from collections.abc import Callable
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.scenarios.drift import ou_ar1_step
from process_control.scenarios.parameter_drift import SlowDrift, drift_reset

# Randomization keys are folded off the plant's own, so the plant sees the same noise with randomization on or off.
_RANDOMIZATION_STREAM = 0x52554E


class RunRandomization[C, R, P](Protocol):
    @property
    def drift(self) -> SlowDrift: ...

    def draw(self, key: jax.Array) -> R: ...

    def params(self, config: C, run: R, excursion: jax.Array) -> P:
        """The benchmark's traced parameters for a run's draw and the current drift excursions."""
        ...


@jax_dataclass
class RandomizedState[S, R]:
    plant: S
    run: R
    excursion: jax.Array


def randomize[C, R, P](
    reset: Callable[..., tuple],
    step: Callable[..., tuple],
    config: C,
    randomization: RunRandomization[C, R, P],
):
    """Wrap a benchmark whose `reset(key, params)` and `step(state, action, key, params)` take traced parameters."""

    def randomized_reset(key: jax.Array):
        draw_key, drift_key = jax.random.split(jax.random.fold_in(key, _RANDOMIZATION_STREAM))
        run = randomization.draw(draw_key)
        excursion = drift_reset(randomization.drift, drift_key)
        plant, observation = reset(key, randomization.params(config, run, excursion))
        return RandomizedState(plant, run, excursion), observation

    def randomized_step(state: RandomizedState, action: jax.Array, key: jax.Array):
        drift = randomization.drift
        excursion = ou_ar1_step(
            state.excursion,
            drift.persistence,
            jnp.sqrt(1.0 - drift.persistence**2),
            jax.random.fold_in(key, _RANDOMIZATION_STREAM),
        )
        plant, observation, reward, done, info = step(state.plant, action, key, randomization.params(config, state.run, excursion))
        return RandomizedState(plant, state.run, excursion), observation, reward, done, info

    return randomized_reset, randomized_step
