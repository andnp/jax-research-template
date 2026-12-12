"""Sensors with a T90 response time, white noise, a measuring range and optional sample-and-hold.

Times are in hours. The BSM1 presets follow Alex et al. (2008), Sec. 7 and Tables 11-14:
https://www2.iea.lth.se/publications/Reports/LTH-IEA-7229.pdf
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.lag_chain import advance_lag_chain, time_constant_for_t90
from process_control.scenarios.drift import random_walk_step

_MINUTE = 1.0 / 60.0


@dataclass(frozen=True)
class SensorClass:
    """Sensor dynamics: a chain of `order` lags reaching 90 % of a step after `t90`, then optionally a
    sample-and-hold every `sample_interval` (continuous when zero) that can report the previous sample.
    """

    t90: float | jax.Array
    order: int
    sample_interval: float = 0.0
    report_previous_sample: bool = False

    def __post_init__(self) -> None:
        if self.order < 0 or self.sample_interval < 0:
            raise ValueError("sensor order and sample interval must be non-negative")
        if self.report_previous_sample and not self.sample_interval:
            raise ValueError("only a sampling sensor can report its previous sample")

    @property
    def time_constant(self) -> float | jax.Array:
        if self.order == 1:
            return jnp.asarray(self.t90) / math.log(10.0)
        return time_constant_for_t90(self.t90, self.order) if self.order else 0.0


BSM1_CLASS_A = SensorClass(t90=1.0 * _MINUTE, order=2)
BSM1_CLASS_B0 = SensorClass(t90=10.0 * _MINUTE, order=8)
BSM1_CLASS_B1 = SensorClass(t90=10.0 * _MINUTE, order=8, sample_interval=5.0 * _MINUTE)
BSM1_CLASS_C0 = SensorClass(t90=20.0 * _MINUTE, order=8)
BSM1_CLASS_C1 = SensorClass(t90=20.0 * _MINUTE, order=8, sample_interval=5.0 * _MINUTE)
BSM1_CLASS_D = SensorClass(t90=0.0, order=0, sample_interval=30.0 * _MINUTE, report_previous_sample=True)


@dataclass(frozen=True)
class SensorParams:
    """A sensor class with its measuring range and noise.

    The noise uses white Gaussian knots every `noise_period`, linearly interpolated in time. A
    sensor carries its boundary value between intervals and the interval key draws only future knots,
    so branching stays reproducible without a jump at an interval boundary. BSM1 sets the standard
    deviation to 2.5 % of the range and the period to one minute.
    """

    sensor_class: SensorClass
    low: float | jax.Array
    high: float | jax.Array
    noise_std: float | jax.Array
    noise_period: float = _MINUTE
    drift_std_per_sqrt_h: float | jax.Array = 0.0

    def __post_init__(self) -> None:
        if self.noise_period <= 0:
            raise ValueError(f"noise period must be positive, got {self.noise_period}")


def first_order_sensor(
    t90: float | jax.Array,
    noise_std: float | jax.Array,
    drift_std_per_sqrt_h: float | jax.Array = 0.0,
    noise_period: float = _MINUTE,
) -> SensorParams:
    """A first-order lag sensor with an unbounded measuring range."""
    return SensorParams(
        SensorClass(t90=t90, order=1),
        low=-jnp.inf,
        high=jnp.inf,
        noise_std=noise_std,
        noise_period=noise_period,
        drift_std_per_sqrt_h=drift_std_per_sqrt_h,
    )


BSM1_OXYGEN_SENSOR = SensorParams(BSM1_CLASS_A, low=0.0, high=10.0, noise_std=0.25)
BSM1_NITRATE_SENSOR = SensorParams(BSM1_CLASS_B0, low=0.0, high=20.0, noise_std=0.5)


@jax_dataclass
class SensorState:
    """Lag stages, the reported and pending samples, and the sampling and noise clocks.

    Clocks are kept as a knot index plus a phase within the period so they stay precise over long runs.
    """

    stages: jax.Array
    reading: jax.Array
    pending: jax.Array
    since_sample: jax.Array
    noise_knot: jax.Array
    noise_phase: jax.Array
    noise_key: jax.Array
    noise_value: jax.Array
    drift_bias: jax.Array
    drift_step: jax.Array


def reset(value: float | jax.Array, params: SensorParams, rng_key: jax.Array) -> SensorState:
    """A sensor settled at `value`, with a fresh sampling period and a noise path drawn from `rng_key`."""
    value = jnp.asarray(value)
    return SensorState(
        stages=jnp.full(params.sensor_class.order, value),
        reading=value,
        pending=value,
        since_sample=jnp.zeros_like(value),
        noise_knot=jnp.zeros((), dtype=jnp.int32),
        noise_phase=jnp.zeros_like(value),
        noise_key=rng_key,
        noise_value=jnp.asarray(jax.random.normal(jax.random.fold_in(rng_key, 0)), dtype=value.dtype),
        drift_bias=jnp.zeros_like(value),
        drift_step=jnp.zeros((), dtype=jnp.int32),
    )


def step(
    state: SensorState,
    true_value: jax.Array,
    params: SensorParams,
    dt: jax.Array,
    noise_key: jax.Array | None = None,
) -> tuple[SensorState, jax.Array]:
    """Advance the sensor over dt with the true value held, returning the reported measurement."""
    sensor = params.sensor_class
    step_key = state.noise_key if noise_key is None else noise_key
    drift_root = jax.random.fold_in(step_key, 0xD21F)
    drift_key = jax.random.fold_in(drift_root, state.drift_step)
    drift_bias = jnp.asarray(
        random_walk_step(state.drift_bias, drift_key, params.drift_std_per_sqrt_h, jnp.sqrt(dt)),
        dtype=state.drift_bias.dtype,
    )
    true_value = true_value + drift_bias
    knots_passed = jnp.floor((state.noise_phase + dt) / params.noise_period)
    new_knot = state.noise_knot + knots_passed.astype(jnp.int32)
    noise_value = jnp.asarray(_noise_value_at(state, params, dt, step_key), dtype=state.noise_value.dtype)
    advanced = dataclasses.replace(
        state,
        stages=jnp.asarray(
            advance_lag_chain(state.stages, true_value, sensor.time_constant, dt), dtype=state.stages.dtype
        ),
        noise_knot=new_knot,
        noise_phase=state.noise_phase + dt - knots_passed * params.noise_period,
        noise_value=noise_value,
        drift_bias=drift_bias,
        drift_step=state.drift_step + 1,
    )
    if not sensor.sample_interval:
        measured = jnp.asarray(_measure(state, true_value, params, dt, step_key), dtype=state.reading.dtype)
        return dataclasses.replace(advanced, reading=measured, pending=measured), measured

    # Every sample time crossed during the step counts; only the last two can still be reported.
    interval = sensor.sample_interval
    elapsed = state.since_sample + dt
    crossed = jnp.floor(elapsed / interval + 1e-6)
    last_offset = jnp.clip(crossed * interval - state.since_sample, 0.0, dt)
    sample_value = jnp.asarray(_measure(state, true_value, params, last_offset, step_key), dtype=state.pending.dtype)
    pending = jnp.where(crossed >= 1, sample_value, state.pending)
    if sensor.report_previous_sample:
        previous = jnp.asarray(
            _measure(state, true_value, params, jnp.maximum(last_offset - interval, 0.0), step_key),
            dtype=state.reading.dtype,
        )
        reading = jnp.where(crossed >= 2, previous, jnp.where(crossed >= 1, state.pending, state.reading))
    else:
        reading = pending
    since_sample = jnp.clip(elapsed - crossed * interval, 0.0, interval)
    return dataclasses.replace(advanced, reading=reading, pending=pending, since_sample=since_sample), reading


def _measure(
    state: SensorState, true_value: jax.Array, params: SensorParams, offset: jax.Array, noise_key: jax.Array
) -> jax.Array:
    """What the sensor would report `offset` into the current step, before any sample-and-hold."""
    sensor = params.sensor_class
    delayed = advance_lag_chain(state.stages, true_value, sensor.time_constant, offset)[-1] if sensor.order else jnp.asarray(true_value)
    return jnp.clip(delayed + _keyed_noise(state, params, offset, noise_key), params.low, params.high)


def _keyed_knot(key: jax.Array, index: jax.Array) -> jax.Array:
    return jax.random.normal(jax.random.fold_in(key, index))


def _keyed_noise(state: SensorState, params: SensorParams, offset: jax.Array, key: jax.Array) -> jax.Array:
    return params.noise_std * _noise_value_at(state, params, offset, key)


def _noise_value_at(state: SensorState, params: SensorParams, offset: jax.Array, key: jax.Array) -> jax.Array:
    position = (state.noise_phase + offset) / params.noise_period
    segment = jnp.floor(position).astype(jnp.int32)
    segment_weight = position - segment
    before_index = state.noise_knot + segment
    first_span = params.noise_period - state.noise_phase
    first_weight = offset / jnp.maximum(first_span, jnp.finfo(state.noise_phase.dtype).tiny)
    weight = jnp.where(segment == 0, first_weight, segment_weight)
    before = jnp.where(segment == 0, state.noise_value, _keyed_knot(key, before_index))
    after_index = before_index + 1
    after = _keyed_knot(key, after_index)
    return (1.0 - weight) * before + weight * after
