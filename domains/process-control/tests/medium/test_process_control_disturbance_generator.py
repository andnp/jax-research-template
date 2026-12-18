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


def _windowed_rollout(rate: float, window: int | None, steps: int, lane_count: int, root_key: jax.Array):
    """Return each lane's drawn first-arrival step and its per-step arrival counts under jit and vmap."""
    specs = (DisturbanceSpec(DISTURBANCE_RAIN_STORM, rate, 1.0, 1.0, first_arrival_window_steps=window),)
    slot_count = required_disturbance_slots(specs)

    def run_lane(lane_key: jax.Array):
        init_key, step_key = jax.random.split(lane_key)
        initial = DisturbanceState.create(specs, init_key, slot_count)

        def step(state: DisturbanceState, index: jax.Array):
            next_state, arrivals = advance_disturbances(
                state,
                specs,
                jax.random.fold_in(step_key, index),
                arrival_weight=jnp.asarray(1.0),
                max_arrival_weight=1.0,
            )
            return next_state, arrivals.counts[0]

        _, counts = jax.lax.scan(step, initial, jnp.arange(steps))
        return initial.first_arrival_step[0], counts

    return jax.jit(jax.vmap(run_lane))(jax.random.split(root_key, lane_count))


def test_guaranteed_arrival_lands_on_the_drawn_step_in_every_lane() -> None:
    """With no Poisson arrivals each windowed lane has exactly one arrival, at its drawn step."""
    drawn, counts = _windowed_rollout(rate=0.0, window=20, steps=40, lane_count=500, root_key=jax.random.key(11))

    assert drawn.shape == (500,)
    assert counts.shape == (500, 40)
    assert jnp.all(counts.sum(axis=1) == 1)
    assert jnp.array_equal(jnp.argmax(counts > 0, axis=1), drawn)
    assert set(drawn.tolist()) == set(range(20))


def test_background_arrivals_never_leave_a_windowed_lane_without_an_event() -> None:
    """Every lane with a window has an arrival inside it, whatever the Poisson draws do."""
    _, counts = _windowed_rollout(rate=0.05, window=20, steps=40, lane_count=500, root_key=jax.random.key(12))

    assert jnp.all(counts[:, :20].sum(axis=1) >= 1)


def test_arrivals_after_the_guaranteed_step_keep_the_configured_rate() -> None:
    """Post-window arrival counts match rate times exposed steps within five Poisson standard deviations."""
    rate = 0.02
    drawn, counts = _windowed_rollout(rate=rate, window=20, steps=400, lane_count=500, root_key=jax.random.key(13))
    indices = jnp.arange(400)
    observed = jnp.sum(jnp.where(indices[None, :] > drawn[:, None], counts, 0))
    exposed = jnp.sum(399 - drawn)
    expected = rate * exposed

    assert abs(float(observed) - float(expected)) < 5 * float(jnp.sqrt(expected))


def test_without_a_window_zero_rate_produces_no_arrivals() -> None:
    """Specs without a window draw no guaranteed event, so a zero-rate spec stays silent."""
    drawn, counts = _windowed_rollout(rate=0.0, window=None, steps=40, lane_count=500, root_key=jax.random.key(14))

    assert jnp.all(drawn == -1)
    assert jnp.all(counts == 0)
