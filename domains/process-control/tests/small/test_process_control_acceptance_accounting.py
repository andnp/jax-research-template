from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
from process_control.acceptance import Coordinate, ParameterVector, Step, Verdict
from process_control.acceptance.accounting import interval_accounting

INTERVALS = 4
PUMP = 0.1
FEED = [0.2, float("nan"), 0.2, 0.2]
Fault = Literal["nan_as_valid", "silent_hold", "nan_state", "missing_flag"]


class Tank:
    """One level tank whose readings hold the last good value on invalid exogenous input.

    Each fault breaks one flag, or the state, so one gate rule fails at a time.
    """

    sensor_units: Mapping[str, str] = {"level": "m3"}
    transfer_units: Mapping[str, str] = {}

    def __init__(self, fault: Fault | None = None) -> None:
        self.fault = fault

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return initial["V"], initial["V"]

    def compile(self, params: jax.Array):
        def transition(
            state: tuple[jax.Array, jax.Array],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key
            level, reading = state
            feed = exogenous["feed"]
            valid = jnp.isfinite(feed)
            drain = 1.5 * jnp.sqrt(level) if self.fault == "nan_state" else 0.0
            candidate = level + params[0] * action["pump"] + feed - drain
            if self.fault == "nan_as_valid":
                new_level = new_reading = candidate
            else:
                new_level = jnp.where(valid, candidate, level)
                new_reading = jnp.where(valid, candidate, reading)
            never_held = self.fault in ("nan_as_valid", "silent_hold")
            status = {
                "held": jnp.array(False) if never_held else ~valid,
                "sensors_valid": jnp.isfinite(new_reading),
                "exogenous_valid": jnp.array(True) if self.fault == "nan_as_valid" else valid,
                "exogenous_in_range": jnp.isfinite(feed) & (feed >= 0.0) & (feed <= 0.25),
                "plant_valid": jnp.array(True) if self.fault == "nan_state" else jnp.isfinite(new_level),
            }
            if self.fault == "missing_flag":
                del status["held"]
            return Step(
                state=(new_level, new_reading),
                sensors={"level": new_reading},
                transfers={},
                status=status,
            )

        return transition

    def inventories(self, state: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
        return {"tank.water": state[0]}

    def sensors(self, state: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
        return {"level": state[1]}


def _params() -> ParameterVector:
    coordinates = (Coordinate("tank.pump_scale", 1.0, "dimensionless", 0.5, 2.0, "test fixture"),)
    return ParameterVector(jnp.array([1.0]), coordinates)


def _run(
    build: Tank,
    *,
    feed: list[float] = FEED,
    pump: float = PUMP,
    always_changing: tuple[str, ...] = ("level",),
    plateau_intervals: Mapping[str, tuple[tuple[int, int], ...]] = {},
):
    return interval_accounting(
        build,
        _params(),
        initial={"V": jnp.array(1.0)},
        actions={"pump": jnp.full(INTERVALS, pump)},
        exogenous={"feed": jnp.array(feed)},
        key=jax.random.key(0),
        always_changing=always_changing,
        motion_tolerances={name: 0.01 for name in always_changing},
        plateau_intervals=plateau_intervals,
    )


def test_honest_build_passes_with_one_injected_nan_exogenous() -> None:
    """The build flags the NaN interval invalid and holds the reading, so every flag agrees with the evidence."""
    result = _run(Tank())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == INTERVALS
    assert (result.held, result.invalid, result.failed) == (1, 1, 0)


def test_range_diagnostic_does_not_make_finite_exogenous_invalid() -> None:
    """G8 treats a plausible-range warning as diagnostic when the finite input advances the state."""
    result = _run(Tank(), feed=[0.4, 0.2, 0.2, 0.2])

    assert result.verdict is Verdict.PASS
    assert (result.held, result.invalid, result.failed) == (0, 0, 0)


def test_nan_exogenous_passed_as_valid_fails_on_exogenous_flag() -> None:
    """Negative control: the NaN interval is reported valid, so the reason names interval 1 and its flag."""
    result = _run(Tank("nan_as_valid"))

    assert result.verdict is Verdict.FAIL
    assert "interval 1" in result.reason
    assert "exogenous_valid" in result.reason


def test_held_reading_reported_as_not_held_fails_on_held_flag() -> None:
    """Negative control: the reading repeats the last good value but held is False, so the gate fails."""
    result = _run(Tank("silent_hold"))

    assert result.verdict is Verdict.FAIL
    assert "interval 1" in result.reason
    assert "held" in result.reason


def test_plant_valid_with_non_finite_state_fails_on_plant_flag() -> None:
    """Negative control: the state goes NaN at interval 1 while plant_valid stays True."""
    result = _run(Tank("nan_state"), feed=[0.0] * INTERVALS)

    assert result.verdict is Verdict.FAIL
    assert "interval 1" in result.reason
    assert "plant_valid" in result.reason


def test_missing_status_flag_is_unavailable_with_the_flag_named() -> None:
    """A build that omits a status flag gives no verdict, and the reason names the missing flag."""
    result = _run(Tank("missing_flag"))

    assert result.verdict is Verdict.UNAVAILABLE
    assert result.evaluated == 0
    assert "held" in result.reason


def test_undeclared_always_changing_sensor_is_unavailable_with_the_name_given() -> None:
    """Naming a sensor the build does not declare gives no verdict."""
    result = _run(Tank(), always_changing=("pressure",))

    assert result.verdict is Verdict.UNAVAILABLE
    assert "pressure" in result.reason


def test_motion_below_tolerance_fails_outside_a_declared_plateau() -> None:
    """A constant sensor outside any declared plateau fails the motion and held audit."""
    result = _run(Tank(), feed=[0.0] * INTERVALS, pump=0.0, plateau_intervals={})

    assert result.verdict is Verdict.FAIL
    assert "interval 0" in result.reason


def test_motion_below_tolerance_is_allowed_in_declared_plateau() -> None:
    """A constant sensor inside [1, 2) is a declared plateau rather than a held interval."""
    result = _run(Tank(), feed=[0.2, 0.0, 0.2, 0.2], pump=0.0, plateau_intervals={"level": ((1, 2),)})

    assert result.verdict is Verdict.PASS
    assert result.held == 0
