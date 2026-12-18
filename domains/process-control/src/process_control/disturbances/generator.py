"""Fixed-shape Poisson rectangular-pulse disturbances.

Rainfall pulse models use Poisson arrivals and random rectangular pulse intensity and duration
(Rodríguez-Iturbe et al., 1987, https://doi.org/10.1029/JD092iD08p09645). Demand pulses use the
same rectangular-pulse construction; time-varying arrivals are thinned from a dominating Poisson
process (Lewis and Shedler, 1979, https://doi.org/10.1002/nav.3800260304; Creaco et al., 2001,
https://www.witpress.com/Secure/elibrary/papers/WRM01/WRM01012FU.pdf). Exponential marks and
durations are the one-parameter positive-valued assumptions of the Poisson rectangular-pulse model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import exp, fsum, isfinite
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp

from process_control._jax_dataclass import jax_dataclass
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM, rain_storm_flow
from process_control.streams import Stream

DEFAULT_DISTURBANCE_SLOTS = 16


def _poisson_tail(mean: float, capacity: int) -> float:
    probability = exp(-mean)
    for count in range(1, capacity + 2):
        probability *= mean / count
    terms = [probability]
    count = capacity + 2
    while probability > 1e-18:
        probability *= mean / count
        terms.append(probability)
        count += 1
    return fsum(terms)


def required_disturbance_slots(
    specs: tuple[DisturbanceSpec, ...],
    *,
    max_arrival_weight: float = 1.0,
    overflow_probability: float = 1e-9,
    minimum: int = 2,
) -> int:
    """Size the fixed event pool from its Poisson active-event tail."""
    if not isfinite(max_arrival_weight) or max_arrival_weight <= 0.0:
        raise ValueError("max_arrival_weight must be finite and positive")
    if not isfinite(overflow_probability) or not 0.0 < overflow_probability < 1.0:
        raise ValueError("overflow_probability must be between zero and one")
    if isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum < 2:
        raise ValueError("minimum disturbance slots must be an integer of at least two")
    mean_active = fsum(
        spec.rate_per_step
        * (max_arrival_weight if spec.time_weighted else 1.0)
        * spec.mean_duration_steps
        for spec in specs
    )
    capacity = int(minimum)
    while _poisson_tail(mean_active, capacity) >= overflow_probability:
        capacity += 1
    return capacity


@dataclass(frozen=True)
class DisturbanceSpec:
    """One event type's mean Poisson rate and positive exponential pulse marks."""

    type_id: int
    rate_per_step: float
    mean_magnitude: float
    mean_duration_steps: float
    time_weighted: bool = False
    first_arrival_window_steps: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.type_id, bool) or not isinstance(self.type_id, Integral):
            raise ValueError("disturbance type_id must be an integer")
        if int(self.type_id) not in {DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM}:
            raise ValueError("disturbance type_id is unsupported")
        for name, value in (
            ("rate_per_step", self.rate_per_step),
            ("mean_magnitude", self.mean_magnitude),
            ("mean_duration_steps", self.mean_duration_steps),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value)):
                raise ValueError(f"{name} must be a finite real number")
        if self.rate_per_step < 0.0:
            raise ValueError("rate_per_step must be non-negative")
        if self.mean_magnitude <= 0.0 or self.mean_duration_steps < 1.0:
            raise ValueError("pulse means must be positive and duration must be at least one step")
        if not isinstance(self.time_weighted, bool):
            raise ValueError("time_weighted must be a bool")
        window = self.first_arrival_window_steps
        if window is not None and (isinstance(window, bool) or not isinstance(window, Integral) or window < 1):
            raise ValueError("first_arrival_window_steps must be a positive integer or None")


@jax_dataclass
class DisturbanceState:
    remaining_steps: jax.Array
    magnitudes: jax.Array
    type_ids: jax.Array
    active_magnitudes: jax.Array
    slot_overflow_count: jax.Array
    first_arrival_step: jax.Array

    @staticmethod
    def create(
        specs: tuple[DisturbanceSpec, ...],
        key: jax.Array,
        slot_count: int = DEFAULT_DISTURBANCE_SLOTS,
        dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> "DisturbanceState":
        if isinstance(slot_count, bool) or not isinstance(slot_count, Integral) or slot_count < 1:
            raise ValueError("slot_count must be a positive integer")
        slot_count = int(slot_count)
        windows = [spec.first_arrival_window_steps for spec in specs]
        window_lengths = jnp.asarray([1 if window is None else window for window in windows], dtype=jnp.float32)
        guaranteed = jnp.asarray([window is not None for window in windows], dtype=jnp.bool_)
        uniforms = jax.random.uniform(key, (len(specs),), dtype=jnp.float32)
        drawn_steps = jnp.minimum(
            jnp.floor(uniforms * window_lengths).astype(jnp.int32),
            window_lengths.astype(jnp.int32) - 1,
        )
        return DisturbanceState(
            remaining_steps=jnp.zeros((slot_count,), dtype=jnp.int32),
            magnitudes=jnp.zeros((slot_count,), dtype=dtype),
            type_ids=jnp.zeros((slot_count,), dtype=jnp.int32),
            active_magnitudes=jnp.zeros((2,), dtype=dtype),
            slot_overflow_count=jnp.zeros((), dtype=jnp.int32),
            first_arrival_step=jnp.where(guaranteed, drawn_steps, -1).astype(jnp.int32),
        )


class DisturbanceArrivals(NamedTuple):
    counts: jax.Array
    magnitudes: jax.Array
    durations: jax.Array


def advance_disturbances(
    state: DisturbanceState,
    specs: tuple[DisturbanceSpec, ...],
    key: jax.Array,
    *,
    arrival_weight: jax.Array,
    max_arrival_weight: float,
) -> tuple[DisturbanceState, DisturbanceArrivals]:
    """Expire prior pulses, sample new arrivals and forced first arrivals, and count arrivals that exceed fixed capacity."""
    expiring = state.remaining_steps == 1
    expired_demand = jnp.sum(
        jnp.where(expiring & (state.type_ids == DISTURBANCE_DEMAND_SLUG), state.magnitudes, 0.0)
    )
    expired_rain = jnp.sum(
        jnp.where(expiring & (state.type_ids == DISTURBANCE_RAIN_STORM), state.magnitudes, 0.0)
    )
    next_state = replace(
        state,
        remaining_steps=jnp.maximum(state.remaining_steps - 1, 0),
        active_magnitudes=jnp.maximum(
            state.active_magnitudes - jnp.stack((expired_demand, expired_rain)), 0.0
        ),
        # Counts advances until the guaranteed arrival: 0 forces it this step, -1 means none.
        first_arrival_step=jnp.where(state.first_arrival_step > 0, state.first_arrival_step - 1, -1),
    )
    remains_active = jnp.stack(
        (
            jnp.any((next_state.remaining_steps > 0) & (next_state.type_ids == DISTURBANCE_DEMAND_SLUG)),
            jnp.any((next_state.remaining_steps > 0) & (next_state.type_ids == DISTURBANCE_RAIN_STORM)),
        )
    )
    next_state = replace(
        next_state,
        active_magnitudes=jnp.where(remains_active, next_state.active_magnitudes, 0.0),
    )
    if not specs:
        empty = jnp.zeros((0,), dtype=state.magnitudes.dtype)
        return next_state, DisturbanceArrivals(empty.astype(jnp.int32), empty, empty.astype(jnp.int32))
    if max_arrival_weight <= 0.0:
        raise ValueError("max_arrival_weight must be positive")

    counts = []
    magnitudes = []
    durations = []
    draws = jax.random.uniform(key, (len(specs), 4), dtype=state.magnitudes.dtype)
    for index, spec in enumerate(specs):
        candidate_rate = spec.rate_per_step * (max_arrival_weight if spec.time_weighted else 1.0)
        candidate_probability = -jnp.expm1(-candidate_rate)
        target_rate = spec.rate_per_step * jnp.clip(arrival_weight, 0.0, max_arrival_weight) if spec.time_weighted else candidate_rate
        target_probability = -jnp.expm1(-target_rate)
        acceptance = target_probability / candidate_probability if spec.time_weighted else jnp.asarray(1.0)
        candidate = draws[index, 0] < candidate_probability
        type_active = jnp.any((next_state.remaining_steps > 0) & (next_state.type_ids == spec.type_id))
        forced = (state.first_arrival_step[index] == 0) & ~type_active
        accepted = (candidate & (draws[index, 1] < acceptance)) | forced
        accepted_count = accepted.astype(jnp.int32)
        free_slots = next_state.remaining_steps == 0
        first_free_slot = free_slots & (jnp.cumsum(free_slots.astype(jnp.int32)) == 1)
        onehot = first_free_slot & accepted
        insert_event = jnp.any(onehot)
        magnitude = -spec.mean_magnitude * jnp.log1p(-draws[index, 2])
        duration = jnp.maximum(
            jnp.ceil(
                jnp.log1p(-draws[index, 3])
                / jnp.log1p(-1.0 / spec.mean_duration_steps)
            ).astype(jnp.int32),
            1,
        )

        active_type = jnp.arange(2) == (spec.type_id - 1)
        next_state = replace(
            next_state,
            remaining_steps=jnp.where(onehot, duration, next_state.remaining_steps),
            magnitudes=jnp.where(onehot, magnitude, next_state.magnitudes),
            type_ids=jnp.where(
                onehot,
                jnp.asarray(spec.type_id, dtype=jnp.int32),
                next_state.type_ids,
            ),
            active_magnitudes=jnp.where(
                active_type,
                next_state.active_magnitudes + jnp.where(insert_event, magnitude, 0.0),
                next_state.active_magnitudes,
            ),
        )
        dropped = accepted_count - insert_event.astype(jnp.int32)
        next_state = replace(next_state, slot_overflow_count=next_state.slot_overflow_count + dropped)
        counts.append(accepted_count)
        magnitudes.append(jnp.where(insert_event, magnitude, 0.0))
        durations.append(jnp.where(insert_event, duration, 0))

    return next_state, DisturbanceArrivals(jnp.stack(counts), jnp.stack(magnitudes), jnp.stack(durations))


class DisturbanceEffects(NamedTuple):
    """A benchmark's composition change for one magnitude of each disturbance type."""

    demand_slug: Callable[[Stream, jax.Array], Stream]
    rain_storm: Callable[[Stream, jax.Array], Stream]


def apply_disturbances(state: DisturbanceState, stream: Stream, effects: DisturbanceEffects) -> Stream:
    """Apply carried sums of active marks, once per disturbance type."""
    demand_total, rain_total = state.active_magnitudes
    stream = effects.demand_slug(stream, demand_total)
    return effects.rain_storm(stream, rain_total)


def disturbed_flow(state: DisturbanceState, flow: jax.Array) -> jax.Array:
    """Flow after the carried rain marks, for scenarios that do not track disturbed composition."""
    return rain_storm_flow(flow, state.active_magnitudes[1])
