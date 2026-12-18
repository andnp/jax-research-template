from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.disturbances.generator import (
    DisturbanceEffects,
    DisturbanceSpec,
    DisturbanceState,
    advance_disturbances,
    apply_disturbances,
    disturbed_flow,
    required_disturbance_slots,
)
from process_control.disturbances.types import (
    DISTURBANCE_DEMAND_SLUG,
    DISTURBANCE_RAIN_STORM,
    RAIN_STORM_FLOW_PER_MAGNITUDE,
)
from process_control.fields import Phase
from process_control.streams import Stream

SCHEMA = ComponentSchema(
    names=("tracer",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("mg/L", Quantity.PROXY, "tracer"),),
)


def _stream(flow: float, tracer: float) -> Stream:
    return Stream(
        flow=jnp.asarray(flow),
        components=jnp.asarray([tracer]),
        temperature_k=jnp.asarray(293.15),
        pressure_pa=jnp.asarray(101_325.0),
        schema=SCHEMA,
        phase=Phase.LIQUID,
    )


def _adding_effects() -> DisturbanceEffects:
    """Each type adds a distinct multiple of its carried total to the tracer."""

    def adding(scale: float):
        def effect(stream: Stream, magnitude: jax.Array) -> Stream:
            return replace(stream, components=stream.components + scale * magnitude)

        return effect

    return DisturbanceEffects(demand_slug=adding(1.0), rain_storm=adding(10.0))


def test_generator_has_fixed_shape_and_lane_specific_sequences_under_jit_vmap() -> None:
    """Jitted lanes retain fixed state shapes and independent, repeatable arrivals."""
    specs = (DisturbanceSpec(DISTURBANCE_DEMAND_SLUG, 0.2, 1.0, 1.0, time_weighted=True),)
    slot_count = required_disturbance_slots(specs, max_arrival_weight=1.5)

    def rollout(root_key: jax.Array) -> tuple[DisturbanceState, jax.Array]:
        lane_keys = jax.random.split(root_key, 4)

        def run_lane(lane_key: jax.Array) -> tuple[DisturbanceState, jax.Array]:
            def step(state: DisturbanceState, index: jax.Array):
                next_state, arrivals = advance_disturbances(
                    state,
                    specs,
                    jax.random.fold_in(lane_key, index),
                    arrival_weight=jnp.asarray(1.0),
                    max_arrival_weight=1.5,
                )
                return next_state, arrivals.counts

            return jax.lax.scan(step, DisturbanceState.create(specs, lane_key, slot_count), jnp.arange(256))

        return jax.vmap(run_lane)(lane_keys)

    compiled = jax.jit(rollout)
    state, counts = compiled(jax.random.key(4))
    repeated_state, repeated_counts = compiled(jax.random.key(4))

    assert state.remaining_steps.shape == (4, slot_count)
    assert state.magnitudes.shape == (4, slot_count)
    assert state.active_magnitudes.shape == (4, 2)
    assert jnp.array_equal(counts, repeated_counts)
    assert jnp.array_equal(state.remaining_steps, repeated_state.remaining_steps)
    assert jnp.all(state.slot_overflow_count == 0)
    assert not jnp.array_equal(counts[0], counts[1])


def test_overlapping_marks_are_combined_once_per_disturbance_type() -> None:
    """Overlapping pulses combine their magnitudes before changing the stream."""
    state = DisturbanceState.create((), jax.random.key(0), 2)
    state = replace(
        state,
        remaining_steps=state.remaining_steps.at[:2].set(jnp.asarray((2, 2))),
        magnitudes=state.magnitudes.at[:2].set(jnp.asarray((2.0, 3.0))),
        type_ids=state.type_ids.at[:2].set(jnp.asarray((DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM))),
        active_magnitudes=jnp.asarray((2.0, 3.0)),
    )

    result = jax.jit(apply_disturbances, static_argnums=2)(state, _stream(100.0, 1.0), _adding_effects())

    assert result.components[0] == pytest.approx(1.0 + 2.0 + 10.0 * 3.0)


def test_disturbed_flow_carries_only_the_rain_storm_total() -> None:
    """Flow-only scenarios see the rain total and ignore demand pulses."""
    state = DisturbanceState.create((), jax.random.key(0), 2)
    state = replace(state, active_magnitudes=jnp.asarray((2.0, 3.0)))

    flow = jax.jit(disturbed_flow)(state, jnp.asarray(100.0))

    assert flow == pytest.approx(100.0 + 3.0 * RAIN_STORM_FLOW_PER_MAGNITUDE)


def test_applying_no_active_marks_preserves_stream_exactly() -> None:
    """Unconditional zero-magnitude application is an exact identity."""
    stream = _stream(0.0, 3.0)

    result = jax.jit(apply_disturbances, static_argnums=2)(
        DisturbanceState.create((), jax.random.key(0), 2), stream, _adding_effects()
    )

    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(stream), strict=True):
        assert jnp.array_equal(actual, expected)


def test_slot_count_is_the_smallest_capacity_below_the_poisson_tail_limit() -> None:
    """Chlorine's maximum weighted occupancy requires seven slots for a 1e-9 tail."""
    specs = (
        DisturbanceSpec(DISTURBANCE_DEMAND_SLUG, 1 / 5_000, 1.5, 500.0, time_weighted=True),
        DisturbanceSpec(DISTURBANCE_RAIN_STORM, 1 / 5_000, 2.0, 500.0),
    )

    assert required_disturbance_slots(specs, max_arrival_weight=4 / 3) == 7
    assert required_disturbance_slots(()) == 2


def test_slot_overflow_increments_when_all_slots_are_active() -> None:
    """An accepted pulse that cannot fit remains observable in the overflow counter."""
    specs = (DisturbanceSpec(DISTURBANCE_RAIN_STORM, 100.0, 1.0, 5.0),)
    state = DisturbanceState.create(specs, jax.random.key(0), 2)
    state = replace(
        state,
        remaining_steps=jnp.full((2,), 5, dtype=jnp.int32),
        magnitudes=jnp.ones((2,)),
        type_ids=jnp.full((2,), DISTURBANCE_DEMAND_SLUG, dtype=jnp.int32),
        active_magnitudes=jnp.asarray((2.0, 0.0)),
    )

    next_state, arrivals = advance_disturbances(
        state,
        specs,
        jax.random.key(5),
        arrival_weight=jnp.asarray(1.0),
        max_arrival_weight=1.0,
    )

    assert arrivals.counts[0] == 1
    assert next_state.slot_overflow_count == 1


def test_expiring_last_mark_clears_its_carried_total() -> None:
    """Expiry removes the final mark without leaving a rounded residual."""
    state = DisturbanceState.create((), jax.random.key(0), 2)
    state = replace(
        state,
        remaining_steps=state.remaining_steps.at[0].set(1),
        magnitudes=state.magnitudes.at[0].set(1.25),
        type_ids=state.type_ids.at[0].set(DISTURBANCE_DEMAND_SLUG),
        active_magnitudes=jnp.asarray((1.25, 0.0)),
    )

    next_state, arrivals = advance_disturbances(
        state,
        (),
        jax.random.key(6),
        arrival_weight=jnp.asarray(1.0),
        max_arrival_weight=1.0,
    )

    assert jnp.all(next_state.active_magnitudes == 0.0)
    assert arrivals.counts.shape == (0,)


@pytest.mark.parametrize("window", [0, -3, True, 2.5])
def test_first_arrival_window_must_be_a_positive_integer(window: object) -> None:
    """Only unset or positive integer windows define a first-arrival guarantee."""
    with pytest.raises(ValueError, match="first_arrival_window_steps"):
        DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.1, 1.0, 2.0, first_arrival_window_steps=window)  # type: ignore[arg-type]


def test_unset_or_positive_first_arrival_window_is_accepted() -> None:
    """Specs default to no window and accept any positive integer window."""
    assert DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.1, 1.0, 2.0).first_arrival_window_steps is None
    assert DisturbanceSpec(DISTURBANCE_RAIN_STORM, 0.1, 1.0, 2.0, first_arrival_window_steps=1).first_arrival_window_steps == 1
