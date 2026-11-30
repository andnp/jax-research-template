"""Derivative action on measurement avoids setpoint kick; Åström and Hägglund (2006), Advanced PID Control, ISA."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass


@dataclass(frozen=True)
class DerivativeParams:
    kd: float | jax.Array


@jax_dataclass
class DerivativeState:
    previous_measurement: jax.Array
    initialized: jax.Array

    @staticmethod
    def create() -> "DerivativeState":
        return DerivativeState(
            previous_measurement=jnp.array(0.0),
            initialized=jnp.array(False),
        )


def reset(rng_key: jax.Array) -> DerivativeState:
    del rng_key
    return DerivativeState.create()


def step(
    state: DerivativeState,
    measurement: jax.Array,
    params: DerivativeParams,
    dt: jax.Array,
) -> tuple[DerivativeState, jax.Array]:
    derivative = jnp.where(
        state.initialized,
        -params.kd * (measurement - state.previous_measurement) / dt,
        jnp.zeros_like(measurement),
    )
    return (
        DerivativeState(
            previous_measurement=measurement,
            initialized=jnp.array(True),
        ),
        derivative,
    )
