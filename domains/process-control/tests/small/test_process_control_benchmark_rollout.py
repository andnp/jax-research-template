import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus
from process_control_benchmarks.episode import EpisodeCause, auto_reset, episode_cause, initial_status, status_info
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    commit_interval,
    interval_key,
    scan_intervals,
    split_step_keys,
)


def test_split_step_keys_returns_stable_distinct_keys() -> None:
    """Split one step key into reproducible, independent interval and reset keys."""
    first = split_step_keys(jax.random.key(4))
    repeated = split_step_keys(jax.random.key(4))

    assert jnp.array_equal(first[0], repeated[0])
    assert jnp.array_equal(first[1], repeated[1])
    assert not jnp.array_equal(first[0], first[1])


def test_interval_key_folds_in_the_interval_index() -> None:
    """Give adjacent simulated intervals distinct reproducible random streams."""
    root = jax.random.key(4)

    assert jnp.array_equal(interval_key(root, jnp.asarray(0)), interval_key(root, jnp.asarray(0)))
    assert not jnp.array_equal(interval_key(root, jnp.asarray(0)), interval_key(root, jnp.asarray(1)))


def test_shared_status_helpers_keep_the_initial_and_terminal_contract() -> None:
    """
    Shared status helpers report the initial success and classify a time limit.
    """
    status = initial_status()
    info = status_info(status, jnp.asarray(True))

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert bool(status.plant_valid & status.sensors_valid & status.exogenous_valid)
    assert int(info["terminal_cause"]) == EpisodeCause.TIME_LIMIT
    assert set(info) == {
        "integration_status",
        "reason",
        "event_index",
        "completed_time_h",
        "retries",
        "segments",
        "location_iterations",
        "transitions",
        "held_last_good",
        "plant_valid",
        "sensors_valid",
        "exogenous_valid",
        "terminal_cause",
    }


def test_normalize_observation_maps_sensor_bounds_to_feature_bounds() -> None:
    """Map configured sensor limits into feature limits in the declared dtype."""
    result = normalize_observation(
        jnp.asarray((5.0, 75.0)),
        jnp.asarray((0.0, 0.0)),
        jnp.asarray((10.0, 150.0)),
        jnp.asarray((0.0, -1.0)),
        jnp.asarray((1.0, 1.0)),
        jnp.float32,
    )

    assert result.dtype == jnp.float32
    assert jnp.allclose(result, jnp.asarray((0.5, 0.0)))


def test_commit_interval_updates_last_good_state_and_reward() -> None:
    """Commit a successful proposal and add its reward to the interval total."""
    current = IntervalCarry(jnp.asarray(1), jnp.asarray(2), jnp.asarray(3.0), jnp.asarray(True), _status(), jnp.asarray(4.0), jnp.asarray(5.0))
    proposal = IntervalProposal(jnp.asarray(6), jnp.asarray(7), jnp.asarray(8.0), jnp.asarray(9.0), _status(), jnp.asarray(10.0))

    result = commit_interval(current, proposal)

    assert result.handle == 6
    assert result.scenario_state == 7
    assert result.reward_sum == 12.0
    assert result.active
    assert result.observation == 8.0
    assert result.metrics == 10.0


def test_commit_interval_holds_last_good_values_on_failure() -> None:
    """Reject a depleted proposal without changing state, reward, observation, or metrics."""
    current = IntervalCarry(jnp.asarray(1), jnp.asarray(2), jnp.asarray(3.0), jnp.asarray(True), _status(), jnp.asarray(4.0), jnp.asarray(5.0))
    proposal = IntervalProposal(
        jnp.asarray(6),
        jnp.asarray(7),
        jnp.asarray(8.0),
        jnp.asarray(9.0),
        _status(AdvanceStatus.DEPLETED, True),
        jnp.asarray(10.0),
    )

    result = commit_interval(current, proposal)

    assert result.handle == 1
    assert result.scenario_state == 2
    assert result.reward_sum == 3.0
    assert not result.active
    assert result.observation == 4.0
    assert result.metrics == 5.0
    assert result.status.integration_status == AdvanceStatus.DEPLETED


def test_scan_intervals_stops_after_a_held_failure() -> None:
    """Stop interval transitions after failure and retain the last successful reward."""
    initial = IntervalCarry(jnp.asarray(0), jnp.asarray(0), jnp.asarray(0.0), jnp.asarray(True), _status(), jnp.asarray(0.0), jnp.asarray(0.0))

    def transition(carry: IntervalCarry[jax.Array, jax.Array, jax.Array], index: jax.Array):
        failed = index == 1
        status = _status(
            jnp.where(failed, AdvanceStatus.DEPLETED, AdvanceStatus.SUCCESS),
            failed,
        )
        return IntervalProposal(
            carry.handle + 1,
            carry.scenario_state + 1,
            carry.observation + 1,
            jnp.asarray(1.0),
            status,
            carry.metrics + 1,
        )

    result = scan_intervals(initial, jnp.arange(3), transition)

    assert result.handle == 1
    assert result.reward_sum == 1.0
    assert not result.active
    assert result.observation == 1.0
    assert result.metrics == 1.0
    assert result.status.integration_status == AdvanceStatus.DEPLETED


def test_episode_cause_prioritizes_held_failure_over_time_limit() -> None:
    """Describe a held failure as truncation even on the time-limit boundary."""
    assert episode_cause(_status(), jnp.asarray(True)) == EpisodeCause.TIME_LIMIT
    assert episode_cause(_status(AdvanceStatus.DEPLETED, True), jnp.asarray(True)) == EpisodeCause.HELD_FAILURE


def test_auto_reset_selects_reset_output_only_after_done() -> None:
    """Return the reset observation and state on done, preserving active episodes otherwise."""
    step_observation = jnp.asarray((1.0,))
    step_state = jnp.asarray(2)
    reset_observation = jnp.asarray((3.0,))
    reset_state = jnp.asarray(4)

    active = auto_reset(jnp.asarray(False), step_observation, step_state, reset_observation, reset_state)
    finished = auto_reset(jnp.asarray(True), step_observation, step_state, reset_observation, reset_state)

    assert jnp.array_equal(active[0], step_observation)
    assert active[1] == step_state
    assert jnp.array_equal(finished[0], reset_observation)
    assert finished[1] == reset_state


def _status(code: AdvanceStatus | jax.Array = AdvanceStatus.SUCCESS, held: bool | jax.Array = False) -> StepStatus:
    return StepStatus(
        integration_status=jnp.asarray(code, dtype=jnp.int32),
        reason=jnp.asarray(0, dtype=jnp.int32),
        event_index=jnp.asarray(-1, dtype=jnp.int32),
        completed_time_h=jnp.asarray(0.0),
        retries=jnp.asarray(0, dtype=jnp.int32),
        segments=jnp.asarray(0, dtype=jnp.int32),
        location_iterations=jnp.asarray(0, dtype=jnp.int32),
        transitions=jnp.asarray(0, dtype=jnp.int32),
        plant_valid=jnp.asarray(code == AdvanceStatus.SUCCESS),
        sensors_valid=jnp.asarray(True),
        exogenous_valid=jnp.asarray(True),
        held_last_good=jnp.asarray(held),
    )
