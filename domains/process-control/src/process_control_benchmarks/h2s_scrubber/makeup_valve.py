"""Sampled makeup-valve hysteresis control."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from process_control._jax_dataclass import jax_dataclass


@jax_dataclass
class MakeupValveParams:
    close_level_mm: float | jax.Array
    reopen_level_mm: float | jax.Array
    initially_closed: bool | jax.Array


@dataclass(frozen=True)
class MakeupValveController:
    def parameter_units(self, output_unit: str, setpoint_unit: str) -> Mapping[str, str]:
        del output_unit, setpoint_unit
        return {
            "close_level_mm": "mm",
            "reopen_level_mm": "mm",
            "initially_closed": "dimensionless",
        }

    def reset(self, key: jax.Array, params: MakeupValveParams) -> jax.Array:
        del key
        return jnp.asarray(params.initially_closed)

    def update(
        self,
        state: jax.Array,
        measurement: jax.Array,
        setpoint: jax.Array,
        params: MakeupValveParams,
        dt: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del setpoint, dt
        level_mm = measurement * 1000.0
        closed = jnp.where(
            level_mm <= params.reopen_level_mm,
            False,
            jnp.where(level_mm >= params.close_level_mm, True, state),
        )
        return closed, (~closed).astype(jnp.float32)


@dataclass(frozen=True)
class MakeupValveActuator:
    def reset(self, params: MakeupValveParams) -> jax.Array:
        return (~jnp.asarray(params.initially_closed)).astype(jnp.float32)

    def apply(
        self,
        state: jax.Array,
        command: jax.Array,
        params: MakeupValveParams,
        dt: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        del state, params, dt
        realized = (command >= 0.5).astype(jnp.float32)
        return realized, realized

    def commit(self, state: jax.Array, realized: jax.Array, params: MakeupValveParams) -> jax.Array:
        del state, params
        return realized

    def output(self, state: jax.Array) -> jax.Array:
        return state
