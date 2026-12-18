"""Small contracts for trace-driven process-control replay."""

import jax.numpy as jnp
import pytest
from process_control.sysid.replay import ReplayCase
from process_control.sysid.resampling import canonicalize
from process_control.sysid.trace import SignalRole, SignalSeries, SignalSpec


def _signal(
    name: str,
    role: SignalRole,
    values: list[float],
    valid: list[bool] | None = None,
) -> SignalSeries:
    return SignalSeries(
        time=jnp.arange(len(values), dtype=jnp.float32),
        values=jnp.asarray(values, dtype=jnp.float32),
        spec=SignalSpec(name, role, "dimensionless"),
        valid=None if valid is None else jnp.asarray(valid),
    )


def _trace(*, invalid_control: bool = False):
    control_valid = [False, True, True] if invalid_control else None
    return canonicalize(
        (
            _signal("slow", SignalRole.CONTROL, [1.0, 2.0, 3.0], control_valid),
            _signal("fast", SignalRole.CONTROL, [10.0, 20.0, 30.0]),
            _signal("load", SignalRole.DISTURBANCE, [100.0, 200.0, 300.0]),
        ),
        jnp.arange(3.0),
        1.0,
    )


def test_replay_rejects_invalid_required_inputs() -> None:
    """Fail at construction, before any replay call, when a required sample is invalid."""
    with pytest.raises(ValueError, match="invalid required samples"):
        ReplayCase(_trace(invalid_control=True))


def test_replay_case_rejects_ranges_crossing_gap_segments() -> None:
    """Prevent a replay from carrying simulator state across a data gap."""
    trace = canonicalize(
        (_signal("load", SignalRole.DISTURBANCE, [1.0, 2.0, 3.0], [True, False, True]),),
        jnp.arange(3.0),
        1.0,
    )

    with pytest.raises(ValueError, match="segment boundary"):
        ReplayCase(trace)
