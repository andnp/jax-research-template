"""Contracts for flagging setpoint steps that hold steady in historian traces."""

import jax.numpy as jnp
import numpy as np
from process_control.sysid.step_tests import setpoint_steps


def _flagged(
    setpoint: list[float],
    valid: list[bool] | None = None,
    *,
    min_step: float = 1.0,
    hold_before: int = 3,
    hold_after: int = 3,
) -> list[int]:
    values = jnp.asarray(setpoint)
    row_valid = jnp.ones(values.shape, dtype=bool) if valid is None else jnp.asarray(valid)
    mask = setpoint_steps(
        values, row_valid, min_step=min_step, hold_before=hold_before, hold_after=hold_after
    )
    return [int(index) for index in np.flatnonzero(np.asarray(mask))]


CLEAN = [0.0] * 8 + [5.0] * 8


class TestStepDetection:
    def test_flags_a_clean_step_once_at_its_first_row(self) -> None:
        """Mark only the row where the setpoint first moves, when it holds on both sides."""
        assert _flagged(CLEAN) == [8]

    def test_ignores_a_change_at_or_below_the_minimum_step(self) -> None:
        """Reject a jump that does not exceed min_step, so noise-sized moves are not excitation."""
        small = [0.0] * 8 + [0.5] * 8
        assert _flagged(small) == []

    def test_requires_the_setpoint_to_hold_before_the_step(self) -> None:
        """Reject a step whose pre-step window is not constant, even though the jump is large."""
        ramping = [0.0, 0.0, 2.0, 0.0, 0.0] + [5.0] * 8
        assert _flagged(ramping) == []

    def test_requires_the_setpoint_to_hold_after_the_step(self) -> None:
        """Reject a step that moves again inside the post-step window."""
        bounced = [0.0] * 8 + [5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0, 6.0]
        assert _flagged(bounced) == []

    def test_rejects_a_step_whose_window_contains_an_invalid_row(self) -> None:
        """Reject a step when any row in its hold windows is marked invalid."""
        valid = [True] * 16
        valid[10] = False
        assert _flagged(CLEAN, valid) == []

    def test_accepts_a_step_when_invalid_rows_lie_outside_its_windows(self) -> None:
        """Keep a step whose hold windows are fully valid even if other rows are not."""
        valid = [True] * 16
        valid[0] = False
        assert _flagged(CLEAN, valid) == [8]

    def test_flags_each_step_in_a_trace_with_several(self) -> None:
        """Flag every qualifying step, including a downward one."""
        trace = [0.0] * 8 + [5.0] * 8 + [0.0] * 8
        assert _flagged(trace) == [8, 16]


class TestStepAtArrayEdges:
    def test_flags_a_step_whose_after_window_ends_on_the_last_row(self) -> None:
        """Keep a step when its post-step window fits exactly within the array."""
        assert _flagged([0.0] * 3 + [5.0] * 4, hold_before=3, hold_after=3) == [3]

    def test_rejects_a_step_whose_after_window_runs_past_the_end(self) -> None:
        """Reject a step when the trace ends before its post-step window is complete."""
        assert _flagged([0.0] * 3 + [5.0] * 3, hold_before=3, hold_after=3) == []

    def test_rejects_a_step_whose_before_window_runs_past_the_start(self) -> None:
        """Reject a step when the trace starts inside its pre-step window."""
        assert _flagged([0.0, 0.0] + [5.0] * 5, hold_before=3, hold_after=2) == []

    def test_never_flags_the_first_row(self) -> None:
        """Keep row 0 unflagged because it has no previous setpoint to step from."""
        assert _flagged([5.0] * 10, hold_before=0, hold_after=0) == []
