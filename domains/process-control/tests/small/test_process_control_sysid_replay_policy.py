"""Contracts for timestamp-aligned replay forcing and failure counts."""

import jax
import jax.numpy as jnp
from process_control.model import StepStatus
from process_control.sysid.resampling import canonicalize
from process_control.sysid.runner import (
    ReplayAction,
    ReplayClip,
    ReplayPolicy,
    count_replay_failures,
    prepare_replay_inputs,
)
from process_control.sysid.trace import SignalRole, SignalSeries, SignalSpec


def _trace():
    time = jnp.arange(3.0)
    trace = canonicalize(
        (
            SignalSeries(time, jnp.array([10.0, 20.0, 30.0]), SignalSpec("setpoint", SignalRole.CONTROL, "dimensionless")),
            SignalSeries(time, jnp.array([0.0, 1.0, 0.0]), SignalSpec("mode", SignalRole.CONTROL, "dimensionless", mode=True)),
            SignalSeries(time, jnp.array([7.0, 8.0, 9.0]), SignalSpec("manual", SignalRole.ACTUATOR, "dimensionless")),
        ),
        time,
        1.0,
    )
    trace.arrays.exogenous["feed"] = jnp.array([1.0, 3.0, 5.0])
    return trace


def test_logged_setpoints_and_manual_outputs_apply_at_their_rows() -> None:
    """Use each setpoint row immediately and force manual output only in manual mode."""
    trace = _trace()
    inputs = prepare_replay_inputs(
        trace,
        {"dose": jnp.zeros(3)},
        ReplayPolicy((ReplayAction("dose", "setpoint", "mode", 1, "manual"),)),
    )
    assert jnp.array_equal(inputs.actions["dose"], jnp.array([10.0, 8.0, 30.0]))


def test_explicit_action_and_exogenous_clips_count_changed_values() -> None:
    """Clip only declared paths while retaining unmodified values in the trace."""
    trace = _trace()
    inputs = prepare_replay_inputs(
        trace,
        {"dose": jnp.array([-1.0, 4.0, 9.0])},
        ReplayPolicy(
            clips=(ReplayClip(("action", "dose"), 0.0, 8.0), ReplayClip(("exogenous", "feed"), 0.0, 2.0))
        ),
    )
    assert jnp.array_equal(inputs.actions["dose"], jnp.array([0.0, 4.0, 8.0]))
    feed = inputs.exogenous["feed"]
    assert isinstance(feed, jax.Array)
    assert jnp.array_equal(feed, jnp.array([1.0, 2.0, 2.0]))
    assert int(inputs.clipped_counts["action/dose"]) == 2
    assert int(inputs.clipped_counts["exogenous/feed"]) == 2
    original_feed = trace.arrays.exogenous["feed"]
    assert isinstance(original_feed, jax.Array)
    assert jnp.array_equal(original_feed, jnp.array([1.0, 3.0, 5.0]))


def test_replay_inputs_accept_candidate_exogenous_values() -> None:
    """Replay a calibrated disturbance series while keeping trace evidence unchanged."""
    trace = _trace()
    candidate = {"feed": jnp.array([2.0, 4.0, 6.0])}

    inputs = prepare_replay_inputs(trace, {"dose": jnp.zeros(3)}, ReplayPolicy(), candidate)

    feed = inputs.exogenous["feed"]
    assert isinstance(feed, jax.Array)
    assert jnp.array_equal(feed, candidate["feed"])
    original_feed = trace.arrays.exogenous["feed"]
    assert isinstance(original_feed, jax.Array)
    assert jnp.array_equal(original_feed, jnp.array([1.0, 3.0, 5.0]))


def test_replay_failure_count_unions_overlapping_status_failures() -> None:
    """Count a row once in total while retaining each applicable category."""
    status = StepStatus(
        integration_status=jnp.zeros(4, dtype=jnp.int32),
        reason=jnp.zeros(4, dtype=jnp.int32),
        event_index=jnp.zeros(4, dtype=jnp.int32),
        completed_time_h=jnp.zeros(4),
        retries=jnp.zeros(4, dtype=jnp.int32),
        segments=jnp.zeros(4, dtype=jnp.int32),
        location_iterations=jnp.zeros(4, dtype=jnp.int32),
        transitions=jnp.zeros(4, dtype=jnp.int32),
        plant_valid=jnp.ones(4, dtype=bool),
        sensors_valid=jnp.array([True, False, True, True]),
        exogenous_valid=jnp.array([True, True, False, True]),
        exogenous_in_range=jnp.ones(4, dtype=bool),
        held_last_good=jnp.array([True, False, False, False]),
    )
    counts = count_replay_failures(status)
    assert int(counts.total) == 3
    assert int(counts.held) == 1
    assert int(counts.sensor_invalid) == 1
    assert int(counts.exogenous_invalid) == 1
