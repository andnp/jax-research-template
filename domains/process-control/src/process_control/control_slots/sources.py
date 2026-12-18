"""Scalar sources used by control drives and loop setpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control.scheduling import Schedule


@dataclass(frozen=True)
class Fixed:
    value: float | jax.Array

    def open_sources(self) -> tuple[Open, ...]:
        return ()


@dataclass(frozen=True)
class Open:
    name: str
    low: float
    high: float
    period: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("open source name must not be empty")
        if self.low > self.high:
            raise ValueError("open source low must not exceed high")
        if self.period is not None and self.period <= 0:
            raise ValueError("open source period must be positive")

    def open_sources(self) -> tuple[Open, ...]:
        return (self,)


class SourceDeclaration(Protocol):
    def open_sources(self) -> tuple[Open, ...]: ...


@dataclass(frozen=True)
class Offset:
    base: Fixed | Schedule | Open
    delta: Open

    def open_sources(self) -> tuple[Open, ...]:
        return (*_open_sources_of(self.base), self.delta)


type Source = Fixed | Schedule | Open
type Setpoint = Source | Offset


def _open_sources_of(source: SourceDeclaration | Schedule) -> tuple[Open, ...]:
    return () if isinstance(source, Schedule) else source.open_sources()


def collect_open_sources(sources: Sequence[SourceDeclaration | Schedule]) -> tuple[Open, ...]:
    return tuple(open_source for source in sources for open_source in _open_sources_of(source))


def evaluate_source(
    source: Source,
    open_values: Mapping[str, jax.Array],
    time: jax.Array,
    context: Mapping[str, jax.Array] | None,
) -> jax.Array:
    if isinstance(source, Fixed):
        return jnp.asarray(source.value)
    if isinstance(source, Schedule):
        return jnp.asarray(source.function(time, {} if context is None else context))
    return jnp.asarray(open_values[source.name])


def evaluate_setpoint(
    source: Setpoint,
    open_values: Mapping[str, jax.Array],
    time: jax.Array,
    context: Mapping[str, jax.Array] | None,
) -> jax.Array:
    if isinstance(source, Offset):
        return evaluate_source(source.base, open_values, time, context) + open_values[source.delta.name]
    return evaluate_source(source, open_values, time, context)
