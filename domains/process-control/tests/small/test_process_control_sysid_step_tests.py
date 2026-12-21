"""Contracts for flagging setpoint steps that hold steady in historian traces."""

import jax.numpy as jnp
import numpy as np
from process_control.sysid.step_tests import (
    fit_first_order_dead_time,
    median_step_response,
    setpoint_steps,
    step_responses,
)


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


STEP_ROWS = (10, 50, 90)
STEP_SIZES = (2.0, -4.0, 1.0)
TIME_CONSTANT = 3.0
LEADS = (1, 2, 5)


def _first_order_trace(n: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return a setpoint and first-order response to its steps, with each step's effect settled before the next."""
    rows = np.arange(n)
    setpoint = np.zeros(n)
    response = np.zeros(n)
    for row, size in zip(STEP_ROWS, STEP_SIZES, strict=True):
        setpoint[row:] += size
        lag = rows - row + 1
        response += np.where(lag > 0, size * (1.0 - np.exp(-lag / TIME_CONSTANT)), 0.0)
    return jnp.asarray(response), jnp.asarray(setpoint)


def _step_mask(n: int) -> jnp.ndarray:
    return jnp.zeros(n, dtype=bool).at[jnp.asarray(STEP_ROWS)].set(True)


def _expected_curve() -> np.ndarray:
    return np.asarray([1.0 - np.exp(-(lead + 1) / TIME_CONSTANT) for lead in LEADS])


class TestStepResponses:
    def test_steps_of_different_size_and_sign_share_one_normalised_curve(self) -> None:
        """Give every step the same first-order curve after dividing by its own setpoint change."""
        n = 130
        response, setpoint = _first_order_trace(n)
        normalised = np.asarray(step_responses(response, setpoint, _step_mask(n), LEADS))
        for row in STEP_ROWS:
            assert np.allclose(normalised[row], _expected_curve(), atol=1e-4)

    def test_rows_that_are_not_steps_are_nan(self) -> None:
        """Leave every non-step row NaN so medians ignore them."""
        n = 130
        response, setpoint = _first_order_trace(n)
        normalised = np.asarray(step_responses(response, setpoint, _step_mask(n), LEADS))
        non_steps = np.setdiff1d(np.arange(n), STEP_ROWS)
        assert np.all(np.isnan(normalised[non_steps]))

    def test_leads_past_the_end_of_the_trace_are_nan(self) -> None:
        """Return NaN for a lead that falls beyond the last row."""
        n = 12
        response, setpoint = _first_order_trace(n)
        steps = jnp.zeros(n, dtype=bool).at[10].set(True)
        normalised = np.asarray(step_responses(response, setpoint, steps, LEADS))
        assert np.isfinite(normalised[10, 0])
        assert np.isnan(normalised[10, 2])

    def test_median_recovers_the_common_curve(self) -> None:
        """Take the median over steps, giving the same curve as each individual step."""
        n = 130
        response, setpoint = _first_order_trace(n)
        median = np.asarray(median_step_response(response, setpoint, _step_mask(n), LEADS))
        assert np.allclose(median, _expected_curve(), atol=1e-4)


class TestFirstOrderDeadTimeFit:
    LAGS = jnp.arange(0.0, 40.0)
    TIME_CONSTANTS = jnp.arange(2.0, 10.0, 1.0)
    DEAD_TIMES = jnp.arange(0.0, 8.0, 1.0)

    def _response(self, gain: float, time_constant: float, dead_time: float) -> jnp.ndarray:
        elapsed = jnp.maximum(self.LAGS - dead_time, 0.0)
        return gain * (1.0 - jnp.exp(-elapsed / time_constant))

    def _fit(self, response: jnp.ndarray) -> tuple[float, float, float]:
        fit = fit_first_order_dead_time(
            self.LAGS, response, time_constants=self.TIME_CONSTANTS, dead_times=self.DEAD_TIMES
        )
        return float(fit.gain), float(fit.time_constant), float(fit.dead_time)

    def test_recovers_known_parameters_from_noiseless_response(self) -> None:
        """Return the generating gain, time constant and dead time when they lie on the grid."""
        gain, time_constant, dead_time = self._fit(self._response(2.5, 6.0, 4.0))
        assert np.allclose([gain, time_constant, dead_time], [2.5, 6.0, 4.0], atol=1e-4)

    def test_recovers_parameters_approximately_under_small_deterministic_noise(self) -> None:
        """Keep the gain within a few percent and the grid point correct under seeded noise."""
        noise = np.random.default_rng(0).normal(scale=0.01, size=self.LAGS.shape[0])
        noisy = self._response(2.5, 6.0, 4.0) + jnp.asarray(noise)
        gain, time_constant, dead_time = self._fit(noisy)
        assert np.isclose(gain, 2.5, rtol=0.05)
        assert time_constant == 6.0
        assert dead_time == 4.0

    def test_ignores_lags_whose_response_is_nan(self) -> None:
        """Skip NaN rows, as a median over sparse step data leaves them, and still recover the parameters."""
        response = np.array(self._response(2.5, 6.0, 4.0))
        response[::5] = np.nan
        gain, time_constant, dead_time = self._fit(jnp.asarray(response))
        assert np.allclose([gain, time_constant, dead_time], [2.5, 6.0, 4.0], atol=1e-4)

    def test_a_dead_time_beyond_every_lag_is_never_selected(self) -> None:
        """Score a grid point whose response is still zero at every lag as a zero-gain fit, not NaN."""
        dead_times = jnp.concatenate((self.DEAD_TIMES, jnp.asarray([100.0])))
        fit = fit_first_order_dead_time(
            self.LAGS, self._response(2.5, 6.0, 4.0), time_constants=self.TIME_CONSTANTS, dead_times=dead_times
        )
        assert np.allclose([float(fit.gain), float(fit.time_constant), float(fit.dead_time)], [2.5, 6.0, 4.0], atol=1e-4)
