from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import jax
from process_control._jax_dataclass import jax_dataclass

from process_control_benchmarks.spaces import BoundedArraySpace


@jax_dataclass
class EnvState[HandleT, ScenarioStateT]:
    handle: HandleT
    scenario_state: ScenarioStateT
    time_index: jax.Array
    episode_step: jax.Array


@jax_dataclass
class EnvParams[ModelParamsT, ScenarioParamsT]:
    model_params: ModelParamsT
    scenario_params: ScenarioParamsT
    constants: dict[str, jax.Array]


@runtime_checkable
class Environment(Protocol):
    def default_params(self) -> object: ...

    def reset(self, key: jax.Array, params: object) -> tuple[jax.Array, object]: ...

    def step(
        self,
        key: jax.Array,
        state: object,
        action: jax.Array,
        params: object,
    ) -> tuple[jax.Array, object, jax.Array, jax.Array, Mapping[str, jax.Array]]: ...

    @property
    def observation_space(self) -> BoundedArraySpace: ...

    @property
    def action_space(self) -> BoundedArraySpace: ...
