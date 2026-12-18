from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from process_control.chemistry.demand_model import compute_demand
from process_control.disturbances.generator import (
    DisturbanceSpec,
    DisturbanceState,
    advance_disturbances,
    apply_disturbances,
    required_disturbance_slots,
)
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM
from process_control.transport import BulkProperties, Composition, Hydraulics, Transport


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
    """Overlapping pulses combine their magnitudes before changing the transport."""
    state = DisturbanceState.create((), jax.random.key(0), 2)
    state = replace(
        state,
        remaining_steps=state.remaining_steps.at[:2].set(jnp.asarray((2, 2))),
        magnitudes=state.magnitudes.at[:2].set(jnp.asarray((2.0, 3.0))),
        type_ids=state.type_ids.at[:2].set(
            jnp.asarray((DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM))
        ),
        active_magnitudes=jnp.asarray((2.0, 3.0)),
    )
    transport = Transport(
        Hydraulics(flow=jnp.asarray(100.0)),
        Composition(
            chlorine_residual=jnp.asarray(1.0),
            demand=jnp.asarray(0.0),
            ammonia=jnp.asarray(0.0),
            turbidity=jnp.asarray(0.0),
            organics=jnp.asarray(0.0),
        ),
        BulkProperties.create(20.0),
    )

    result = jax.jit(apply_disturbances)(state, transport)

    assert result.hydraulics.flow == pytest.approx(130.0)
    assert result.composition.ammonia == pytest.approx(0.2 * (100.0 / 130.0) + 0.6)
    assert result.composition.turbidity == pytest.approx(49.0)
    assert result.composition.organics == pytest.approx(1.0 * (100.0 / 130.0) + 0.9)


def test_applying_no_active_marks_preserves_transport_exactly() -> None:
    """Unconditional zero-magnitude application is an exact identity."""
    transport = Transport(
        Hydraulics(flow=jnp.asarray(0.0)),
        Composition(
            chlorine_residual=jnp.asarray(1.0),
            demand=compute_demand(jnp.asarray(3.0), jnp.asarray(5.0), jnp.asarray(4.0)),
            ammonia=jnp.asarray(3.0),
            turbidity=jnp.asarray(4.0),
            organics=jnp.asarray(5.0),
        ),
        BulkProperties.create(20.0),
    )

    result = jax.jit(apply_disturbances)(DisturbanceState.create((), jax.random.key(0), 2), transport)

    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(transport), strict=True):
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
