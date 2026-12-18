from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.heldout import SensorThreshold, heldout_error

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

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> jax.Array:
        return initial["level"]

    def compile(self, params: jax.Array):
        outflow_per_root_m = params[0] / 3600.0

        def transition(
            level: jax.Array,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key

            def rate(height: jax.Array) -> jax.Array:
                outflow = outflow_per_root_m * jnp.sqrt(jnp.maximum(height, 0.0))
                return (action["inflow"] - exogenous["evap"] - outflow) / AREA

            step = DT / SUBSTEPS
            new_level = level
            for _ in range(SUBSTEPS):
                k1 = rate(new_level)
                k2 = rate(new_level + 0.5 * step * k1)
                k3 = rate(new_level + 0.5 * step * k2)
                k4 = rate(new_level + step * k3)
                new_level = new_level + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6

            return Step(
                state=new_level,
                sensors={"level": new_level},
                transfers={"tank.water": action["inflow"] * DT},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(new_level),
                    "exogenous_valid": jnp.isfinite(exogenous["evap"]),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": AREA * state}

    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"level": state}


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
) -> GateResult:
    return heldout_error(
        TankBuild(),
        params,
        initial={"level": jnp.array(LEVEL_0)},
        actions={"inflow": jnp.full((INTERVALS,), INFLOW)},
        exogenous={"evap": jnp.zeros((INTERVALS,))} if exogenous is None else exogenous,
        rows={"level": REFERENCE_LEVELS},
        thresholds=thresholds,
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
    def test_sensor_unit_differing_from_threshold_unit_is_unavailable(self) -> None:
        """A threshold stated in millimetres cannot be compared with a build that reports the level in metres."""
        thresholds = {"level": SensorThreshold("mm", rmse=2.0, peak=5.0)}

        result = _run(_vector(OUTLET), thresholds=thresholds)

        assert result.verdict is Verdict.UNAVAILABLE
        assert result.evaluated == 0
        assert "units" in result.reason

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
