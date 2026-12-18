import jax
import jax.numpy as jnp
from process_control.disturbances.generator import (
    DisturbanceSpec,
    DisturbanceState,
    advance_disturbances,
    required_disturbance_slots,
)
from process_control.disturbances.types import DISTURBANCE_DEMAND_SLUG, DISTURBANCE_RAIN_STORM


def test_long_rollout_matches_poisson_pulse_rates_and_mark_means() -> None:
    """Ten legacy horizons reproduce the configured per-type rates and exponential mark means."""
    specs = (
        DisturbanceSpec(DISTURBANCE_DEMAND_SLUG, 1 / 5_000, 1.5, 500.0, time_weighted=True),
        DisturbanceSpec(DISTURBANCE_RAIN_STORM, 1 / 5_000, 2.0, 500.0),
    )
    steps = 50_000
    lane_count = 64
    slot_count = required_disturbance_slots(specs, max_arrival_weight=4 / 3)

    def run_lane(lane_key: jax.Array):
        def step(
            carry: tuple[DisturbanceState, jax.Array, jax.Array, jax.Array], index: jax.Array
        ):
            state, counts, magnitudes, durations = carry
            next_state, arrivals = advance_disturbances(
                state,
                specs,
                jax.random.fold_in(lane_key, index),
                arrival_weight=jnp.asarray(1.0),
                max_arrival_weight=4 / 3,
            )
            return (
                next_state,
                counts + arrivals.counts,
                magnitudes + arrivals.magnitudes,
                durations + arrivals.durations,
            ), None

        initial = (
            DisturbanceState.create(specs, lane_key, slot_count),
            jnp.zeros((len(specs),), dtype=jnp.int32),
            jnp.zeros((len(specs),), dtype=jnp.float32),
            jnp.zeros((len(specs),), dtype=jnp.float32),
        )
        return jax.lax.scan(step, initial, jnp.arange(steps))[0]

    lane_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.key(19), jnp.arange(lane_count))
    states, counts, magnitude_sums, duration_sums = jax.jit(jax.vmap(run_lane))(lane_keys)
    total_counts = counts.sum(axis=0)
    magnitude_means = magnitude_sums.sum(axis=0) / total_counts
    duration_means = duration_sums.sum(axis=0) / total_counts
    active = states.remaining_steps > 0
    actual_active_magnitudes = jnp.stack(
        (
            jnp.sum(
                jnp.where(active & (states.type_ids == DISTURBANCE_DEMAND_SLUG), states.magnitudes, 0.0),
                axis=-1,
            ),
            jnp.sum(
                jnp.where(active & (states.type_ids == DISTURBANCE_RAIN_STORM), states.magnitudes, 0.0),
                axis=-1,
            ),
        ),
        axis=-1,
    )

    assert jnp.all(states.slot_overflow_count == 0)
    assert jnp.allclose(states.active_magnitudes, actual_active_magnitudes)
    assert jnp.all(jnp.abs(total_counts - 640) <= 96)
    assert jnp.allclose(magnitude_means, jnp.asarray((1.5, 2.0)), rtol=0.15)
    assert jnp.allclose(duration_means, jnp.asarray((500.0, 500.0)), rtol=0.15)


def test_time_of_day_thinning_follows_flow_profile() -> None:
    """Accepted demand-slug arrivals concentrate in the high-flow half of each day."""
    specs = (DisturbanceSpec(DISTURBANCE_DEMAND_SLUG, 0.05, 1.0, 2.0, time_weighted=True),)
    steps_per_day = 96
    days = 10
    slot_count = required_disturbance_slots(specs, max_arrival_weight=1.5)

    def run_lane(lane_key: jax.Array) -> tuple[DisturbanceState, jax.Array]:
        def step(carry: tuple[DisturbanceState, jax.Array], index: jax.Array):
            state, counts_by_quarter = carry
            phase = index % steps_per_day
            arrival_weight = 1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * phase / steps_per_day)
            next_state, arrivals = advance_disturbances(
                state,
                specs,
                jax.random.fold_in(lane_key, index),
                arrival_weight=arrival_weight,
                max_arrival_weight=1.5,
            )
            quarter = phase // 24
            counts_by_quarter = counts_by_quarter.at[quarter].add(arrivals.counts[0])
            return (next_state, counts_by_quarter), None

        initial = (DisturbanceState.create(specs, jax.random.key(0), slot_count), jnp.zeros((4,), dtype=jnp.int32))
        return jax.lax.scan(step, initial, jnp.arange(steps_per_day * days))[0]

    lane_keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.key(27), jnp.arange(64))
    states, quarterly_counts = jax.jit(jax.vmap(run_lane))(lane_keys)
    active = states.remaining_steps > 0
    active_magnitudes = jnp.sum(
        jnp.where(active & (states.type_ids == DISTURBANCE_DEMAND_SLUG), states.magnitudes, 0.0),
        axis=-1,
    )
    high_flow_count = quarterly_counts[:, :2].sum()
    low_flow_count = quarterly_counts[:, 2:].sum()

    assert jnp.all(states.slot_overflow_count == 0)
    assert jnp.allclose(states.active_magnitudes[:, 0], active_magnitudes)
    assert jnp.all(states.active_magnitudes[:, 1] == 0.0)
    assert high_flow_count > 1.5 * low_flow_count
