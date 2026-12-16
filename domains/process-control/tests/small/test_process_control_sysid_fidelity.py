"""Contracts for ground-truth Rule 1 fidelity checks."""

import jax.numpy as jnp
from process_control.sysid.fidelity import BlockCheckSpec, Rule1Tolerance, check_rule1_block
from process_control.sysid.resampling import canonicalize
from process_control.sysid.trace import SignalRole, SignalSeries, SignalSpec
from process_control.sysid.windows import TraceWindow


def _trace(values: list[float]):
    time = jnp.arange(len(values), dtype=jnp.float32)
    return canonicalize(
        (SignalSeries(time, jnp.asarray(values), SignalSpec("y", SignalRole.MEASUREMENT, "unit")),),
        time,
        1.0,
    )


def test_rule1_uses_explicit_absolute_and_relative_tolerances() -> None:
    """Measure each valid row against the caller's declared tolerance formula."""
    reference = _trace([2.0, 4.0, 8.0])
    candidate = _trace([2.1, 4.5, 8.9])
    spec = BlockCheckSpec((Rule1Tolerance("y", absolute=0.11, relative=0.01),))

    result = check_rule1_block(reference, candidate, TraceWindow(0, 3, 3, 3), spec)

    assert result[0].valid_count == 3
    assert result[0].maximum_absolute_error > 0.89
    assert not result[0].passed


def test_rule1_fails_when_the_block_has_no_measured_rows() -> None:
    """Do not treat an empty evidence block as a successful validation."""
    reference = _trace([float("nan"), float("nan")])

    result = check_rule1_block(
        reference,
        reference,
        TraceWindow(0, 2, 0, 2),
        BlockCheckSpec((Rule1Tolerance("y", 0.0, 0.0),)),
    )

    assert result[0].valid_count == 0
    assert not result[0].passed
