import jax
import jax.numpy as jnp
from process_control.integration_records import AdvanceStatus
from process_control.model import StepStatus
from process_control_benchmarks.observations import normalize_observation
from process_control_benchmarks.rollout import (
    IntervalCarry,
    IntervalProposal,
    commit_interval,
    interval_key,
    scan_intervals,
    split_step_keys,
)
from process_control_benchmarks.status import initial_status, status_info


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


def test_shared_status_helpers_report_initial_status_fields() -> None:
    """Shared status helpers expose validity and integration fields without episode metadata."""
    status = initial_status()
    info = status_info(status)

    assert status.integration_status == AdvanceStatus.SUCCESS
    assert bool(status.plant_valid & status.sensors_valid & status.exogenous_valid)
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
        "exogenous_in_range",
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
    """Reject a failed proposal without changing state, reward, observation, or metrics."""
    current = IntervalCarry(jnp.asarray(1), jnp.asarray(2), jnp.asarray(3.0), jnp.asarray(True), _status(), jnp.asarray(4.0), jnp.asarray(5.0))
    proposal = IntervalProposal(
        jnp.asarray(6),
        jnp.asarray(7),
        jnp.asarray(8.0),
        jnp.asarray(9.0),
        _status(AdvanceStatus.EVENT_LOCATION_FAILED, True),
        jnp.asarray(10.0),
    )

    result = commit_interval(current, proposal)

    assert result.handle == 1
    assert result.scenario_state == 2
    assert result.reward_sum == 3.0
    assert not result.active
    assert result.observation == 4.0
    assert result.metrics == 5.0
    assert result.status.integration_status == AdvanceStatus.EVENT_LOCATION_FAILED


def test_scan_intervals_stops_after_a_held_failure() -> None:
    """Stop interval transitions after failure and retain the last successful reward."""
    initial = IntervalCarry(jnp.asarray(0), jnp.asarray(0), jnp.asarray(0.0), jnp.asarray(True), _status(), jnp.asarray(0.0), jnp.asarray(0.0))

    def transition(carry: IntervalCarry[jax.Array, jax.Array, jax.Array], index: jax.Array):
        failed = index == 1
        status = _status(
            jnp.where(failed, AdvanceStatus.EVENT_LOCATION_FAILED, AdvanceStatus.SUCCESS),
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
    assert result.status.integration_status == AdvanceStatus.EVENT_LOCATION_FAILED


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
        exogenous_in_range=jnp.asarray(True),
        held_last_good=jnp.asarray(held),
    )
