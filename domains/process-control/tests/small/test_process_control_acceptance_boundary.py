from collections.abc import Mapping
from typing import override

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance import Build, Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.boundary import boundary_alignment

AREA = 2.0
DT = 1.0
LEVEL_0 = 0.1
INFLOW = 0.5
INTERVALS = 6


class SingleTank:
    """Pure-JAX tank: dh/dt = (q - cd*sqrt(h)) / A, with a level sensor; implements Build directly."""

    sensor_units: Mapping[str, str] = {"level": "m"}
    transfer_units: Mapping[str, str] = {"tank.water": "m3"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> jax.Array:
        return initial["level"]

    def compile(self, params: jax.Array):
        cd = params[0]

        def transition(
            level: jax.Array,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            inflow = action["inflow"]
            new_level = level + DT * (inflow - cd * jnp.sqrt(level)) / AREA
            finite = jnp.isfinite(new_level)
            return Step(
                state=new_level,
                sensors={"level": new_level},
                transfers={"tank.water": inflow * DT},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": finite,
                    "exogenous_valid": jnp.isfinite(inflow),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": AREA * state}

    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"level": state}


class MisreadInitialTank(SingleTank):
    """Reads its initial boundary 0.25 m high; later transition readings are correct."""

    @override
    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"level": state + INFLOW * DT / AREA}


class BlindTank(SingleTank):
    """Declares a level sensor but cannot read it from the initial state."""

    @override
    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {}


def _params() -> ParameterVector:
    coordinate = Coordinate("tank.outlet.cd", 0.0, "m3/h", 0.0, 1.0, "test fixture")
    return ParameterVector(jnp.array([0.0]), (coordinate,))


def _inflows(intervals: int, value: float = INFLOW) -> dict[str, jax.Array]:
    return {"inflow": jnp.full((intervals,), value)}


def _ramp_level(boundary: int) -> float:
    return LEVEL_0 + boundary * INFLOW * DT / AREA


def _ramp_rows() -> dict[str, jax.Array]:
    return {"level": jnp.array([_ramp_level(k) for k in range(INTERVALS + 1)])}


def _run(
    build: Build,
    *,
    actions: Mapping[str, jax.Array] | None = None,
    rows: Mapping[str, jax.Array] | None = None,
) -> GateResult:
    actions = _inflows(INTERVALS) if actions is None else actions
    return boundary_alignment(
        build,
        _params(),
        initial={"level": jnp.array(LEVEL_0)},
        actions=actions,
        exogenous={},
        rows=_ramp_rows() if rows is None else rows,
        key=jax.random.key(0),
    )


def test_ramp_build_passes_boundary_alignment() -> None:
    """A linear ramp with analytic levels aligns at all N+1 boundaries, including the initial one."""
    result = _run(SingleTank())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == INTERVALS + 1
    assert result.held == result.invalid == result.failed == 0
    assert result.worst_case is not None and result.worst_case < 1e-9


def test_predictions_shifted_by_one_row_fail() -> None:
    """Negative control: pairing each boundary with its neighbour's recorded row must fail."""
    rows = _ramp_rows()["level"]
    shifted = {"level": jnp.concatenate((rows[:1], rows[:-1]))}

    result = _run(SingleTank(), rows=shifted)

    assert result.verdict is Verdict.FAIL
    assert result.worst_case == pytest.approx(INFLOW * DT / AREA, rel=1e-6)


def test_wrong_initial_reading_fails_even_when_later_boundaries_align() -> None:
    """Negative control: boundary 0 comes from the build's initial state, so a biased read must fail."""
    result = _run(MisreadInitialTank())

    assert result.verdict is Verdict.FAIL
    assert result.worst_case == pytest.approx(INFLOW * DT / AREA, rel=1e-6)


def test_build_returning_n_boundaries_instead_of_n_plus_one_fails() -> None:
    """A run over N-1 intervals returns N boundaries and cannot match N+1 recorded rows."""
    result = _run(SingleTank(), actions=_inflows(INTERVALS - 1))

    assert result.verdict is Verdict.FAIL
    assert result.worst_case is None
    assert "returned" in result.reason


def test_non_finite_exogenous_input_is_counted_as_invalid_and_fails() -> None:
    """A NaN action invalidates its interval and every later one; the gate must not pass."""
    actions = {"inflow": jnp.full((INTERVALS,), INFLOW).at[2].set(jnp.nan)}

    result = _run(SingleTank(), actions=actions)

    assert result.verdict is Verdict.FAIL
    assert result.invalid >= 1


def test_build_that_cannot_read_its_initial_boundary_is_unavailable() -> None:
    """A recorded sensor the build cannot read at boundary 0 yields no verdict."""
    result = _run(BlindTank())

    assert result.verdict is Verdict.UNAVAILABLE
    assert result.evaluated == 0
    assert "initial boundary" in result.reason


def test_sensor_absent_from_the_build_makes_the_gate_unavailable() -> None:
    """A recorded sensor the build never declares is reported as unavailable, not passed."""
    rows = {**_ramp_rows(), "flow": jnp.zeros(INTERVALS + 1)}

    result = _run(SingleTank(), rows=rows)

    assert result.verdict is Verdict.UNAVAILABLE
    assert "flow" in result.reason
