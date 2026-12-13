"""Hashable environment configs that build an environment and its params."""

from __future__ import annotations

from dataclasses import dataclass

import jax
from rl_components.env_protocol import EnvProtocol

from rl_envs.gymnax_bridge import make_gymnax_env_by_id
from rl_envs.process_control_bridge import make_process_control_env


@dataclass(frozen=True)
class GymnaxConfig:
    """A registered Gymnax environment, with continuous actions normalized to ``[-1, 1]`` if asked.

    ``max_steps_in_episode`` replaces the environment's episode cutoff when given.
    """

    env_id: str
    normalized: bool = False
    max_steps_in_episode: int | None = None

    def build(self) -> tuple[EnvProtocol[jax.Array, object, jax.Array, object], object]:
        env, env_params = make_gymnax_env_by_id(self.env_id, normalized=self.normalized)
        if self.max_steps_in_episode is None:
            return env, env_params
        return env, env_params.replace(max_steps_in_episode=self.max_steps_in_episode)


@dataclass(frozen=True)
class ProcessControlConfig:
    """A process-control benchmark, optionally pinned to one named scenario."""

    env_id: str
    scenario: str | None = None

    def build(self) -> tuple[EnvProtocol[jax.Array, object, jax.Array, object], None]:
        overrides = {} if self.scenario is None else {"scenario": self.scenario}
        return make_process_control_env(self.env_id, **overrides), None
