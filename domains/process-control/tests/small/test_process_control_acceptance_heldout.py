from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.heldout import SensorThreshold, StateThreshold, heldout_error

AREA = 2.0
DT = 1.0
LEVEL_0 = 0.1
INFLOW = 0.5
INTERVALS = 6
SUBSTEPS = 20
FINE_STEPS = 2000
TRUE_OUTFLOW = 1800.0
OUTLET = Coordinate("tank.outlet.flow_at_1m", TRUE_OUTFLOW, "m3/h", 0.0, 3600.0, "test fixture")
UNUSED = Coordinate("tank.sensor.offset", 0.5, "m", -1.0, 1.0, "test fixture")
THRESHOLDS = {"level": SensorThreshold("m", rmse=0.002, peak=0.005)}


class TankBuild:
    """Pure-JAX tank with a level sensor; outflow is set by params[0] and every other coordinate is ignored."""

    sensor_units: Mapping[str, str] = {"level": "m"}
    transfer_units: Mapping[str, str] = {"tank.water": "m3"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> Mapping[str, Mapping[str, jax.Array]]:
        return {"A": {"volume_m3": AREA * initial["level"]}}

    def compile(self, params: jax.Array):
        outflow_per_root_m = params[0] / 3600.0

        def transition(
            state: Mapping[str, Mapping[str, jax.Array]],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key
            volume = state["A"]["volume_m3"]

            def rate(height: jax.Array) -> jax.Array:
                outflow = outflow_per_root_m * jnp.sqrt(jnp.maximum(height, 0.0))
                return action["inflow"] - exogenous["evap"] - outflow

            step = DT / SUBSTEPS
            new_volume = volume
            for _ in range(SUBSTEPS):
                k1 = rate(new_volume / AREA)
                k2 = rate((new_volume + 0.5 * step * k1) / AREA)
                k3 = rate((new_volume + 0.5 * step * k2) / AREA)
                k4 = rate((new_volume + step * k3) / AREA)
                new_volume = new_volume + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6

            return Step(
                state={"A": {"volume_m3": new_volume}},
                sensors={"level": new_volume / AREA},
                transfers={"tank.water": action["inflow"] * DT},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(new_volume),
                    "exogenous_valid": jnp.isfinite(exogenous["evap"]),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: Mapping[str, Mapping[str, jax.Array]]) -> dict[str, jax.Array]:
        return {"tank.water": state["A"]["volume_m3"]}

    def sensors(self, state: Mapping[str, Mapping[str, jax.Array]]) -> Mapping[str, jax.Array]:
        return {"level": state["A"]["volume_m3"] / AREA}


def _reference_levels(outflow_m3h: float) -> jax.Array:
    """Boundary levels from a fine-step RK4 integration of the tank ODE in numpy, independent of the build."""
    outflow_per_root_m = outflow_m3h / 3600.0
    step = DT / FINE_STEPS

    def rate(height: float) -> float:
        return (INFLOW - outflow_per_root_m * np.sqrt(max(height, 0.0))) / AREA

    level = LEVEL_0
    levels = [level]
    for _ in range(INTERVALS):
        for _ in range(FINE_STEPS):
            k1 = rate(level)
            k2 = rate(level + 0.5 * step * k1)
            k3 = rate(level + 0.5 * step * k2)
            k4 = rate(level + step * k3)
            level += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        levels.append(level)
    return jnp.asarray(levels)


REFERENCE_LEVELS = _reference_levels(TRUE_OUTFLOW)


def _vector(*coordinates: Coordinate) -> ParameterVector:
    return ParameterVector(jnp.asarray([coordinate.value for coordinate in coordinates]), coordinates)


def _run(
    params: ParameterVector,
    *,
    exogenous: Mapping[str, jax.Array] | None = None,
    thresholds: Mapping[str, SensorThreshold] = THRESHOLDS,
    rows: Mapping[str, jax.Array] | None = None,
    state_rows: Mapping[tuple[str, ...], jax.Array] | None = None,
    state_thresholds: Mapping[tuple[str, ...], StateThreshold] | None = None,
    state_units: Mapping[tuple[str, ...], str] | None = None,
) -> GateResult:
    return heldout_error(
        TankBuild(),
        params,
        initial={"level": jnp.array(LEVEL_0)},
        actions={"inflow": jnp.full((INTERVALS,), INFLOW)},
        exogenous={"evap": jnp.zeros((INTERVALS,))} if exogenous is None else exogenous,
        rows={"level": REFERENCE_LEVELS} if rows is None else rows,
        thresholds=thresholds,
        state_rows={} if state_rows is None else state_rows,
        state_thresholds={} if state_thresholds is None else state_thresholds,
        state_units={} if state_units is None else state_units,
        key=jax.random.key(0),
    )


class TestFrozenFitError:
    def test_correct_frozen_vector_passes_with_no_invalid_intervals(self) -> None:
        """The true coefficient reproduces the reference levels at every boundary, with all intervals valid."""
        result = _run(_vector(OUTLET))

        assert result.verdict is Verdict.PASS
        assert result.evaluated == INTERVALS
        assert result.held == result.invalid == result.failed == 0
        assert result.worst_case is not None and result.worst_case <= 1.0

    def test_coordinate_perturbed_five_percent_fails_the_level_threshold(self) -> None:
        """A 5 percent error in the outflow coefficient moves the level beyond its RMSE and peak limits."""
        perturbed = Coordinate(OUTLET.path, TRUE_OUTFLOW * 1.05, OUTLET.unit, OUTLET.low, OUTLET.high, OUTLET.source)

        result = _run(_vector(perturbed))

        assert result.verdict is Verdict.FAIL
        assert "level" in result.reason
        assert result.worst_case is not None and result.worst_case > 1.0

    def test_named_state_path_passes_with_its_own_boundary_rows_and_limits(self) -> None:
        """A named nested state path is scored at all N+1 boundaries with its own limits."""
        path = ("A", "volume_m3")
        result = _run(
            _vector(OUTLET),
            thresholds={},
            state_rows={path: AREA * REFERENCE_LEVELS},
            state_thresholds={path: StateThreshold(unit="m3", rmse=0.002, peak=0.005)},
            state_units={path: "m3"},
        )

        assert result.verdict is Verdict.PASS
        assert result.evaluated == INTERVALS
        assert result.worst_case is not None and result.worst_case < 1e-4

    def test_named_state_path_uses_its_own_threshold(self) -> None:
        """A state path outside its own threshold fails even when the sensor gate is omitted."""
        path = ("A", "volume_m3")
        rows = (AREA * REFERENCE_LEVELS).at[0].add(0.01)
        result = _run(
            _vector(OUTLET),
            thresholds={},
            state_rows={path: rows},
            state_thresholds={path: StateThreshold(unit="m3", rmse=0.001, peak=0.001)},
            state_units={path: "m3"},
        )

        assert result.verdict is Verdict.FAIL
        assert "state A.volume_m3" in result.reason

    def test_state_oracle_in_litres_converts_to_the_native_volume_unit(self) -> None:
        """A litre-valued state oracle is converted to cubic metres before scoring."""
        path = ("A", "volume_m3")
        result = _run(
            _vector(OUTLET),
            thresholds={},
            state_rows={path: 1000.0 * AREA * REFERENCE_LEVELS},
            state_thresholds={path: StateThreshold(unit="L", rmse=2.0, peak=5.0)},
            state_units={path: "m3"},
        )

        assert result.verdict is Verdict.PASS
        assert result.worst_case is not None and result.worst_case < 1e-4

    def test_non_finite_exogenous_input_counts_as_invalid_and_fails(self) -> None:
        """A NaN evaporation reading invalidates its interval and the gate must not pass."""
        evaporation = jnp.zeros((INTERVALS,)).at[2].set(jnp.nan)

        result = _run(_vector(OUTLET), exogenous={"evap": evaporation})

        assert result.verdict is Verdict.FAIL
        assert result.invalid >= 1
        assert "invalid" in result.reason


class TestSensitivityProbe:
    def test_build_ignoring_a_coordinate_fails_the_probe(self) -> None:
        """A coordinate that moves no named sensor fails even when the frozen levels match the reference."""
        result = _run(_vector(OUTLET, UNUSED))

        assert result.verdict is Verdict.FAIL
        assert UNUSED.path in result.reason
        assert result.worst_case is not None and result.worst_case <= 1.0


class TestUnavailable:
    def test_missing_state_path_is_unavailable(self) -> None:
        """A requested state path absent from the build cannot receive a held-out verdict."""
        path = ("missing", "state")
        result = _run(
            _vector(OUTLET),
            thresholds={},
            state_rows={path: AREA * REFERENCE_LEVELS},
            state_thresholds={path: StateThreshold(unit="m3", rmse=0.002, peak=0.005)},
            state_units={path: "m3"},
        )

        assert result.verdict is Verdict.UNAVAILABLE
        assert "missing.state" in result.reason

    def test_sensor_oracle_in_millimetres_converts_to_the_build_unit(self) -> None:
        """Millimetre oracle rows and thresholds are converted once to the build's metre unit."""
        thresholds = {"level": SensorThreshold("mm", rmse=2.0, peak=5.0)}

        result = _run(_vector(OUTLET), thresholds=thresholds, rows={"level": 1000.0 * REFERENCE_LEVELS})

        assert result.verdict is Verdict.PASS
        assert result.worst_case is not None and result.worst_case < 1e-4

    def test_sensor_oracle_dimension_mismatch_raises(self) -> None:
        """A mass-valued oracle cannot be compared to a length sensor."""
        thresholds = {"level": SensorThreshold("kg", rmse=2.0, peak=5.0)}

        with pytest.raises(ValueError, match="cannot convert"):
            _run(_vector(OUTLET), thresholds=thresholds)

    def test_zero_coordinate_is_probed_across_its_range(self) -> None:
        """A zero-valued coordinate that the build ignores is probed, so the probe reports it as inert."""
        zero = Coordinate("tank.sensor.zero", 0.0, "m", -1.0, 1.0, "test fixture")

        result = _run(_vector(OUTLET, zero))

        assert result.verdict is Verdict.FAIL
        assert "tank.sensor.zero" in result.reason

    def test_coordinate_with_no_range_is_unavailable(self) -> None:
        """A coordinate whose bounds coincide with its value has no admissible step, so the probe cannot run."""
        pinned = Coordinate("tank.sensor.pinned", 0.0, "m", 0.0, 0.0, "test fixture")

        result = _run(_vector(OUTLET, pinned))

        assert result.verdict is Verdict.UNAVAILABLE
        assert "tank.sensor.pinned" in result.reason
