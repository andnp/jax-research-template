from collections.abc import Mapping
from typing import override

import jax
import jax.numpy as jnp
from process_control.acceptance import Build, Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.delay import delay_isolation

AREA = 2.0
DT = 60.0
INTERVALS = 8
INFLOW = 0.0015
LEVEL_0 = 1.0
CD = 0.002
TAU = 120.0
DELAYED_TAU = 300.0
SENSOR_PATHS = ("tank.sensor.tau",)
MEASUREMENTS = ("level",)
INVENTORY = "tank.water"


class LaggedSensorTank:
    """Pure-JAX tank with a first-order lagged level sensor; tau is a coordinate. Implements Build directly."""

    sensor_units: Mapping[str, str] = {"level": "m"}
    transfer_units: Mapping[str, str] = {"tank.inflow": "m3", "tank.outflow": "m3"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return initial["level"], initial["level"]

    def outflow_level(self, level: jax.Array, reading: jax.Array) -> jax.Array:
        """The level that drives the outlet; the correct build uses the true level."""
        del reading
        return level

    def sensor_level(self, level: jax.Array, reading: jax.Array, tau: jax.Array) -> jax.Array:
        """First-order lag of the true level towards the sensor reading with time constant tau."""
        alpha = 1.0 - jnp.exp(-DT / tau)
        return reading + alpha * (level - reading)

    def compile(self, params: jax.Array):
        cd, tau = params[0], params[1]

        def transition(
            state: tuple[jax.Array, jax.Array],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            level, reading = state
            inflow = action["inflow"]
            outflow_level = self.outflow_level(level, reading)
            outflow = cd * jnp.sqrt(outflow_level) * DT
            new_level = level + (inflow * DT - outflow) / AREA
            new_reading = self.sensor_level(new_level, reading, tau)
            return Step(
                state=(new_level, new_reading),
                sensors={"level": new_reading},
                transfers={"tank.inflow": inflow * DT, "tank.outflow": -outflow},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(new_reading),
                    "exogenous_valid": jnp.isfinite(inflow),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
        return {INVENTORY: AREA * state[0]}

    def sensors(self, state: tuple[jax.Array, jax.Array]) -> Mapping[str, jax.Array]:
        return {"level": state[1]}


class OutflowFromLaggedSensor(LaggedSensorTank):
    """Draws the outlet from the lagged reading, the mechanism behind the SDK tank's 1.5 mm error."""

    @override
    def outflow_level(self, level: jax.Array, reading: jax.Array) -> jax.Array:
        return reading


class SensorIgnoresLag(LaggedSensorTank):
    """Reports the true level whatever tau is, so the delay coordinate changes nothing."""

    @override
    def sensor_level(self, level: jax.Array, reading: jax.Array, tau: jax.Array) -> jax.Array:
        del reading, tau
        return level


def _vector(cd: float, tau: float) -> ParameterVector:
    coordinates = (
        Coordinate("tank.outlet.cd", CD, "dimensionless", 0.0, 0.1, "test fixture"),
        Coordinate("tank.sensor.tau", TAU, "s", 1.0, 600.0, "test fixture"),
    )
    return ParameterVector(jnp.array([cd, tau]), coordinates)


def _run(build: Build, *, delayed: ParameterVector | None = None, inflow: jax.Array | None = None) -> GateResult:
    if inflow is None:
        inflow = jnp.full((INTERVALS,), INFLOW)
    return delay_isolation(
        build,
        _vector(CD, TAU),
        delayed=_vector(CD, DELAYED_TAU) if delayed is None else delayed,
        sensor_paths=SENSOR_PATHS,
        measurement_sensors=MEASUREMENTS,
        initial={"level": jnp.array(LEVEL_0)},
        actions={"inflow": inflow},
        exogenous={},
        key=jax.random.key(0),
    )


def test_lagged_sensor_build_passes_with_physics_unchanged_and_sensor_moved() -> None:
    """Changing only tau leaves the true level, inventory and transfers identical while the reading moves."""
    result = _run(LaggedSensorTank())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == 2 * INTERVALS
    assert result.held == result.invalid == result.failed == 0
    assert result.worst_case is not None and result.worst_case <= 1e-5


def test_outflow_from_lagged_reading_fails_on_the_inventory_it_moves() -> None:
    """Negative control: drawing the outlet from the lagged reading moves the water inventory with tau."""
    result = _run(OutflowFromLaggedSensor())

    assert result.verdict is Verdict.FAIL
    assert result.worst_case is not None and result.worst_case > 1e-5
    assert result.reason.startswith(f"inventory {INVENTORY} moved by")


def test_sensor_that_ignores_tau_fails_because_no_measurement_moves() -> None:
    """Negative control: a delay coordinate that changes no output is a failure, not a vacuous pass."""
    result = _run(SensorIgnoresLag())

    assert result.verdict is Verdict.FAIL
    assert "changed no measurement sensor" in result.reason


def test_change_in_a_non_sensor_coordinate_is_unavailable() -> None:
    """A second vector that also changes the outlet coefficient cannot isolate the sensor delay."""
    result = _run(LaggedSensorTank(), delayed=_vector(CD * 1.5, DELAYED_TAU))

    assert result.verdict is Verdict.UNAVAILABLE
    assert result.evaluated == 0
    assert "tank.outlet.cd" in result.reason


def test_non_finite_inflow_counts_as_invalid_and_fails() -> None:
    """A NaN inflow invalidates its interval, so the gate cannot pass on NaN physics."""
    result = _run(LaggedSensorTank(), inflow=jnp.full((INTERVALS,), INFLOW).at[2].set(jnp.nan))

    assert result.verdict is Verdict.FAIL
    assert result.invalid > 0
