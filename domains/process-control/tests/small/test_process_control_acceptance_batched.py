from collections.abc import Mapping
from typing import override

import jax
import jax.numpy as jnp
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.batched import LANE_AXIS, batched_transition

AREA = 2.0
DT = 1.0
LEVEL_0 = 0.1
INFLOW = 0.5
DELTA = 0.5
LANES = 3
HORIZON = 6
CHANGE_LANE = 0
CHANGE_INDEX = 2


def _tank_step(level: jax.Array, inflow: jax.Array | float, cd: jax.Array) -> jax.Array:
    return level + DT * (inflow - cd * jnp.sqrt(level)) / AREA


class TankBuild:
    """Pure-JAX tank: dh/dt = (q - cd*sqrt(h)) / A, with a level sensor; implements Build directly."""

    sensor_units: Mapping[str, str] = {"level": "m"}
    transfer_units: Mapping[str, str] = {"tank.water": "m3"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> jax.Array:
        return initial["level"]

    def next_level(self, level: jax.Array, inflow: jax.Array, cd: jax.Array) -> jax.Array:
        return _tank_step(level, inflow, cd)

    def compile(self, params: jax.Array):
        cd = params[0]

        def transition(
            level: jax.Array,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            new_level = self.next_level(level, action["inflow"], cd)
            return Step(
                state=new_level,
                sensors={"level": new_level},
                transfers={"tank.water": action["inflow"] * DT},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(new_level),
                    "exogenous_valid": jnp.isfinite(action["inflow"]),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": AREA * state}

    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"level": state}


class LeakingTank(TankBuild):
    """Each tank's level is pulled toward the batch mean, so lanes couple through a collective."""

    @override
    def next_level(self, level: jax.Array, inflow: jax.Array, cd: jax.Array) -> jax.Array:
        stepped = _tank_step(level, inflow, cd)
        return stepped + 0.1 * (jax.lax.pmean(level, LANE_AXIS) - level)


class NonTraceableTank(TankBuild):
    """Branches in Python on the traced level, which cannot compile under jit."""

    @override
    def next_level(self, level: jax.Array, inflow: jax.Array, cd: jax.Array) -> jax.Array:
        if float(level) > 0.0:
            return _tank_step(level, inflow, cd)
        return level


class ActionIgnoringTank(TankBuild):
    """Always integrates the nominal inflow and never reads the commanded one."""

    @override
    def next_level(self, level: jax.Array, inflow: jax.Array, cd: jax.Array) -> jax.Array:
        del inflow
        return _tank_step(level, INFLOW, cd)


class KeyedTank:
    """Wraps a tank with a typed PRNG key beside its level, as the adapter state does."""

    sensor_units = TankBuild.sensor_units
    transfer_units = TankBuild.transfer_units

    def __init__(self, tank: TankBuild) -> None:
        self._tank = tank

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
        return {"level": self._tank.initial_state(params, initial), "key": jax.random.key(7)}

    def compile(self, params: jax.Array):
        step = self._tank.compile(params)

        def transition(
            state: dict[str, jax.Array],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            stepped = step(state["level"], action, exogenous, key)
            return Step(
                state={"level": stepped.state, "key": jax.random.split(state["key"])[0]},
                sensors=stepped.sensors,
                transfers=stepped.transfers,
                status=stepped.status,
            )

        return transition

    def inventories(self, state: dict[str, jax.Array]) -> dict[str, jax.Array]:
        return self._tank.inventories(state["level"])

    def sensors(self, state: dict[str, jax.Array]) -> Mapping[str, jax.Array]:
        return self._tank.sensors(state["level"])


class ProfileTank(TankBuild):
    """Adds a two-point vector sensor beside the scalar level, as published benchmarks do for reactor states."""

    @override
    def compile(self, params: jax.Array):
        transition = super().compile(params)

        def with_profile(
            level: jax.Array,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            step = transition(level, action, exogenous, key)
            return Step(step.state, {**step.sensors, "profile": jnp.stack([step.state, 2.0 * step.state])}, step.transfers, step.status)

        return with_profile

    @override
    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"level": state, "profile": jnp.stack([state, 2.0 * state])}


def _params() -> ParameterVector:
    coordinate = Coordinate("tank.outlet.cd", 0.2, "m3/h", 0.0, 1.0, "test fixture")
    return ParameterVector(jnp.array([0.2]), (coordinate,))


def _run(
    build: TankBuild | KeyedTank,
    *,
    change_index: int = CHANGE_INDEX,
    first_affected: int = CHANGE_INDEX + 1,
) -> GateResult:
    return batched_transition(
        build,
        _params(),
        initial={"level": jnp.array(LEVEL_0)},
        actions={"inflow": jnp.full((HORIZON,), INFLOW)},
        exogenous={},
        key=jax.random.key(0),
        lanes=LANES,
        changed_lane=CHANGE_LANE,
        change_index=change_index,
        command="inflow",
        delta=DELTA,
        first_affected=first_affected,
    )


def test_correct_tank_passes_with_first_affected_one_boundary_after_the_change() -> None:
    """A command at interval k first reaches the level sensor at boundary k+1, and other lanes match exactly."""
    result = _run(TankBuild())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == 2 * LANES * HORIZON
    assert result.held == result.invalid == result.failed == 0
    assert result.worst_case is not None and result.worst_case <= 1e-12


def test_lane_coupled_through_a_batch_collective_fails_isolation() -> None:
    """Negative control: the other lanes depend on the changed lane through the batch mean."""
    result = _run(LeakingTank())

    assert result.verdict is Verdict.FAIL
    assert "isolation" in result.reason
    assert result.worst_case is not None and result.worst_case > 1e-12


def test_build_that_fails_to_trace_fails_with_the_exception_named() -> None:
    """A Python branch on the traced state cannot compile; the gate reports the error instead of crashing."""
    result = _run(NonTraceableTank())

    assert result.verdict is Verdict.FAIL
    assert "did not trace" in result.reason
    assert "ConcretizationTypeError" in result.reason


def test_build_that_ignores_the_action_fails_because_the_change_reaches_no_sensor() -> None:
    """Negative control: a changed command that moves no sensor in its own lane must fail."""
    result = _run(ActionIgnoringTank())

    assert result.verdict is Verdict.FAIL
    assert "reached no sensor" in result.reason


def test_first_affected_off_by_one_fails() -> None:
    """Negative control: naming the change index itself, rather than the boundary after it, must fail."""
    result = _run(TankBuild(), first_affected=CHANGE_INDEX)

    assert result.verdict is Verdict.FAIL
    assert "expected boundary" in result.reason


def test_typed_key_leaf_is_ignored_when_scoring_lanes() -> None:
    """A PRNG key in the state is not scored; the numeric level still passes isolation."""
    result = _run(KeyedTank(TankBuild()))

    assert result.verdict is Verdict.PASS, result.reason
    assert result.worst_case is not None and result.worst_case <= 1e-12


def test_numeric_leaves_are_still_compared_beside_a_typed_key_leaf() -> None:
    """Negative control: a lane coupling in the numeric level still fails with a key leaf present."""
    result = _run(KeyedTank(LeakingTank()))

    assert result.verdict is Verdict.FAIL


def test_vector_sensor_beside_scalar_sensors_is_scored_per_boundary() -> None:
    """A sensor with a trailing axis is reduced per boundary, so mixed sensor shapes still pass."""
    result = _run(ProfileTank())

    assert result.verdict is Verdict.PASS, result.reason
    assert result.worst_case is not None and result.worst_case <= 1e-12
