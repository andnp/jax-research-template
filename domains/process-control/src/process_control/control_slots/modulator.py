"""Group transforms for declared handle commands."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp

from process_control.actuators.duty_cycle import is_on
from process_control.control_slots.sources import Open, Source, collect_open_sources, evaluate_source


class ModulatorKind(Protocol):
    def apply(self, value: jax.Array, time: jax.Array) -> jax.Array: ...


@dataclass(frozen=True)
class DutyCycle:
    period: float

    def __post_init__(self) -> None:
        if self.period <= 0.0:
            raise ValueError("duty-cycle period must be positive")

    def apply(self, value: jax.Array, time: jax.Array) -> jax.Array:
        return is_on(time, value, self.period)


@dataclass(frozen=True)
class Modulator:
    handles: tuple[str, ...]
    kind: ModulatorKind
    input: Source

    def __post_init__(self) -> None:
        if not self.handles:
            raise ValueError("modulator must name at least one handle")

    def open_sources(self) -> tuple[Open, ...]:
        return collect_open_sources((self.input,))

    def active(
        self, open_values: dict[str, jax.Array], time: jax.Array, context: Mapping[str, jax.Array] | None
    ) -> jax.Array:
        fraction = evaluate_source(self.input, open_values, time, context)
        return self.kind.apply(fraction, time)


def apply_modulator(
    modulator: Modulator,
    commands: dict[str, jax.Array],
    active: jax.Array,
) -> dict[str, jax.Array]:
    return {name: jnp.where(active, command, jnp.zeros_like(command)) if name in modulator.handles else command for name, command in commands.items()}
