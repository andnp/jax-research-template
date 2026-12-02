"""Clipped ratio control for feed-forward dosing from a measured process quantity."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class RatioParams:
    ratio: float
    output_min: float
    output_max: float


def output(measurement: jax.Array, params: RatioParams) -> jax.Array:
    return jnp.clip(params.ratio * measurement, params.output_min, params.output_max)
