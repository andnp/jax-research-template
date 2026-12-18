"""Named action bounds and encoding for declared open sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import gcd

import jax
import jax.numpy as jnp

from process_control.control_slots.sources import SourceDeclaration, collect_open_sources
from process_control.scheduling import Schedule


@dataclass(frozen=True)
class Action:
    name: str
    low: float
    high: float
    period: int


@dataclass(frozen=True)
class ActionSpace:
    actions: tuple[Action, ...]
    env_step_period: int

    @classmethod
    def collect(cls, declarations: Sequence[SourceDeclaration | Schedule], default_period: int) -> ActionSpace:
        if default_period <= 0:
            raise ValueError("default decision period must be positive")

        ordered: list[Action] = []
        by_name: dict[str, Action] = {}
        for source in collect_open_sources(declarations):
            action = Action(
                name=source.name,
                low=source.low,
                high=source.high,
                period=source.period if source.period is not None else default_period,
            )
            previous = by_name.get(action.name)
            if previous is not None:
                if (previous.low, previous.high) != (action.low, action.high):
                    raise ValueError(f"shared action {action.name!r} has mismatched bounds")
                if previous.period != action.period:
                    raise ValueError(f"shared action {action.name!r} has mismatched decision periods")
                continue
            by_name[action.name] = action
            ordered.append(action)

        periods = tuple(action.period for action in ordered)
        env_step_period = gcd(*periods) if periods else default_period
        return cls(actions=tuple(ordered), env_step_period=env_step_period)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    @property
    def periods(self) -> tuple[int, ...]:
        return tuple(action.period for action in self.actions)

    @property
    def low(self) -> jax.Array:
        return jnp.asarray(tuple(action.low for action in self.actions))

    @property
    def high(self) -> jax.Array:
        return jnp.asarray(tuple(action.high for action in self.actions))

    def encode(self, values: Mapping[str, float | jax.Array]) -> jax.Array:
        if set(values) != set(self.names):
            raise ValueError(f"action names must be exactly {self.names}")
        if not self.actions:
            return jnp.empty((0,))
        return jnp.stack(tuple(jnp.asarray(values[action.name]) for action in self.actions))

    def decode(self, vector: jax.Array) -> dict[str, jax.Array]:
        if vector.ndim != 1 or vector.shape[0] != len(self.actions):
            raise ValueError(f"action vector must have shape ({len(self.actions)},)")
        return {action.name: vector[index] for index, action in enumerate(self.actions)}
