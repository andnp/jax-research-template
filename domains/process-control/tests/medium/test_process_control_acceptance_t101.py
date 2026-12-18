"""T-101 coupled-tank trial: synthetic held-out generator and a standalone pure-JAX reference build.

Source: the blind authoring trial packet, projects/process-control-baselines/results/tank-authoring-32692e50/
(standalone-brief.md for the equipment record, author/START.md for the interval convention, evaluator/generate.py
for the synthetic held-out trace and its RK4 step). The trace is synthetic; the equipment values are the brief's
selected manufacturer values, and the discharge coefficient is the evaluator's synthetic truth.
"""

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.batched import batched_transition
from process_control.acceptance.boundary import boundary_alignment
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.delay import delay_isolation
from process_control.acceptance.faults import FaultCase, fault_injection
from process_control.acceptance.heldout import SensorThreshold, heldout_error

GENERATOR_DT_S = 0.02
SAMPLE_PERIOD_S = 2.0
GENERATOR_ROWS = 181
TANK_RADIUS_CM = 4.45 / 2.0
TANK_AREA_CM2 = math.pi * TANK_RADIUS_CM**2
ORIFICE_AREA_CM2 = math.pi * (0.48 / 2.0) ** 2
DISCHARGE_COEFFICIENT = 0.62
GRAVITY_CM_S2 = 981.0
PUMP_ML_S_PER_V = 3.3
SENSOR_CM_PER_V = 6.1
INITIAL_LEVEL_CM = 10.0


def command(kind: str, elapsed_s: float) -> float:
    """Return the pump voltage at elapsed time for the named trace."""
    if kind == "author":
        if elapsed_s < 30.0:
            return 4.0
        if elapsed_s < 120.0:
            return 6.0
        if elapsed_s < 200.0:
            return 3.0
        if elapsed_s < 280.0:
            return 7.0
        return 2.0
    if elapsed_s < 40.0:
        return 5.0
    if elapsed_s < 100.0:
        return 2.5
    if elapsed_s < 180.0:
        return 6.5
    if elapsed_s < 260.0:
        return 4.0
    return 7.0


def _rate_cm_s(level_cm: float, voltage: float) -> float:
    level_cm = max(level_cm, 0.0)
    inflow_cm3_s = PUMP_ML_S_PER_V * voltage
    outflow_cm3_s = DISCHARGE_COEFFICIENT * ORIFICE_AREA_CM2 * math.sqrt(2.0 * GRAVITY_CM_S2 * level_cm)
    return (inflow_cm3_s - outflow_cm3_s) / TANK_AREA_CM2


def _advance_cm(level_cm: float, voltage: float, duration_s: float) -> float:
    for _ in range(round(duration_s / GENERATOR_DT_S)):
        k1 = _rate_cm_s(level_cm, voltage)
        k2 = _rate_cm_s(level_cm + GENERATOR_DT_S * k1 / 2.0, voltage)
        k3 = _rate_cm_s(level_cm + GENERATOR_DT_S * k2 / 2.0, voltage)
        k4 = _rate_cm_s(level_cm + GENERATOR_DT_S * k3, voltage)
        level_cm += GENERATOR_DT_S * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return level_cm


def trace(kind: str) -> list[tuple[float, float, float]]:
    """Return (elapsed_s, command_V, level_cm) per boundary; the command is held over each interval."""
    level_cm = INITIAL_LEVEL_CM
    samples: list[tuple[float, float, float]] = []
    for index in range(GENERATOR_ROWS):
        elapsed_s = index * SAMPLE_PERIOD_S
        voltage = command(kind, elapsed_s)
        samples.append((elapsed_s, voltage, level_cm))
        if index + 1 < GENERATOR_ROWS:
            level_cm = _advance_cm(level_cm, voltage, SAMPLE_PERIOD_S)
    return samples


def hidden_commands_v() -> tuple[float, ...]:
    """Pump command applied over each of the 180 intervals of the held-out trace."""
    return tuple(voltage for _, voltage, _ in trace("hidden")[:-1])


def hidden_sensor_v() -> tuple[float, ...]:
    """Held-out LT101 reading at the 181 boundaries, in volts as the historian records it."""
    return tuple(level_cm / SENSOR_CM_PER_V for _, _, level_cm in trace("hidden"))


TANK_DIAMETER_M = 0.0445
ORIFICE_DIAMETER_M = 0.0048
TANK_AREA_M2 = math.pi * TANK_DIAMETER_M**2 / 4.0
ORIFICE_AREA_M2 = math.pi * ORIFICE_DIAMETER_M**2 / 4.0
GRAVITY_M_S2 = 9.81
SENSOR_M_PER_V = 0.061
PUMP_M3_H_PER_V = PUMP_ML_S_PER_V * 3600.0 / 1e6
INITIAL_LEVEL_M = INITIAL_LEVEL_CM / 100.0
SUBSTEPS = 100


def parameters(sensor_lag_s: float = 0.0) -> ParameterVector:
    """Reference parameters; the sensor lag is the only coordinate that leaves the physics unchanged."""
    coordinates = (
        Coordinate(
            "T101.outlet.cd",
            DISCHARGE_COEFFICIENT,
            "dimensionless",
            0.3,
            1.0,
            "T-101 evaluator generate.py synthetic discharge coefficient; the brief leaves it unknown",
        ),
        Coordinate(
            "T101.pump.gain",
            PUMP_M3_H_PER_V,
            "m3/h/V",
            0.0,
            0.1,
            "brief: pump delivery 3.3 mL/s per volt",
        ),
        Coordinate(
            "T101.sensor.lag",
            sensor_lag_s,
            "s",
            0.0,
            10.0,
            "brief: negligible sensor lag",
        ),
    )
    values = jnp.asarray([coordinate.value for coordinate in coordinates])
    return ParameterVector(values, coordinates)


@dataclass(eq=False)
class T101Build:
    """Standalone JAX build of the tank; each knob injects one fault, defaults implement the physics."""

    period_s: float = SAMPLE_PERIOD_S
    depth_as_volume: bool = False
    outflow_from_lag: bool = False
    boundary_zero_offset_m: float = 0.0

    sensor_units: Mapping[str, str] = field(
        init=False, compare=False, repr=False, default_factory=lambda: {"LT101": "V"}
    )
    transfer_units: Mapping[str, str] = field(
        init=False,
        compare=False,
        repr=False,
        default_factory=lambda: {"T101.inflow": "m3", "T101.outflow": "m3"},
    )

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, ...]:
        level = initial["level"]
        return (level, level, jnp.asarray(self.boundary_zero_offset_m, dtype=level.dtype))

    def sensors(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        _, lagged, offset = state
        reading_m = TANK_AREA_M2 * lagged if self.depth_as_volume else lagged
        return {"LT101": (reading_m + offset) / SENSOR_M_PER_V}

    def inventories(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        return {"T101.water": TANK_AREA_M2 * state[0]}

    def compile(self, params: jax.Array):
        cd = params[0]
        gain_m3_s_per_v = params[1] / 3600.0
        tau = params[2]
        dt = self.period_s / SUBSTEPS
        from_lag = self.outflow_from_lag

        def outflow(head: jax.Array) -> jax.Array:
            return cd * ORIFICE_AREA_M2 * jnp.sqrt(2.0 * GRAVITY_M_S2 * jnp.maximum(head, 0.0))

        def transition(
            state: tuple[jax.Array, ...],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            level0, lag0, _ = state
            inflow = gain_m3_s_per_v * action["P101_V"]

            def substep(carry: tuple[jax.Array, ...], _: None) -> tuple[tuple[jax.Array, ...], None]:
                level, lag, outflow_sum = carry
                head = lag if from_lag else level

                def rate(height: jax.Array) -> jax.Array:
                    return (inflow - outflow(lag if from_lag else height)) / TANK_AREA_M2

                k1 = rate(level)
                k2 = rate(level + dt / 2.0 * k1)
                k3 = rate(level + dt / 2.0 * k2)
                k4 = rate(level + dt * k3)
                next_level = level + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

                slope = (next_level - level) / dt
                decay = jnp.exp(-dt / tau)
                next_lag = next_level - slope * tau + (lag - level + slope * tau) * decay

                next_head = next_lag if from_lag else next_level
                outflow_sum = outflow_sum + dt * (outflow(head) + outflow(next_head)) / 2.0
                return (next_level, next_lag, outflow_sum), None

            zero = jnp.zeros_like(level0)
            (level, lag, outflow_total), _ = jax.lax.scan(substep, (level0, lag0, zero), None, length=SUBSTEPS)
            next_state = (level, lag, jnp.zeros_like(level))
            readings = self.sensors(next_state)
            return Step(
                state=next_state,
                sensors=readings,
                transfers={"T101.inflow": inflow * self.period_s, "T101.outflow": -outflow_total},
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(readings["LT101"]),
                    "exogenous_valid": jnp.array(True),
                    "plant_valid": jnp.isfinite(level),
                },
            )

        return transition


class TestIndependentChecks:
    """Physics the reference build must satisfy before any gate is scored."""

    def test_blocked_outlet_gains_exactly_the_pumped_volume(self) -> None:
        """With the outlet blocked, 4 V for 2 s from 100 mm adds 3.3 mL/s per volt times 8 volt-seconds."""
        with jax.enable_x64(True):
            build = T101Build()
            blocked = parameters().values.at[0].set(0.0)
            transition = build.compile(blocked)
            state0 = build.initial_state(blocked, {"level": jnp.asarray(INITIAL_LEVEL_M)})
            step = transition(state0, {"P101_V": jnp.asarray(4.0)}, {}, jax.random.key(0))
            gained = build.inventories(step.state)["T101.water"] - build.inventories(state0)["T101.water"]

            assert jnp.allclose(gained, 26.4e-6, rtol=1e-9, atol=0.0), float(gained)

    def test_held_out_trace_has_181_boundaries_two_seconds_apart(self) -> None:
        """The held-out trace has one reading per 2 s boundary and one command per interval."""
        samples = trace("hidden")

        assert len(samples) == 181
        assert [elapsed for elapsed, _, _ in samples[:3]] == [0.0, 2.0, 4.0]
        assert len(hidden_commands_v()) == 180


CHANGED_INTERVAL = 15
FIRST_AFFECTED_BOUNDARY = 16
G6_TOLERANCE = 1e-7
THRESHOLDS = {"LT101": SensorThreshold("V", rmse=2.0 / 61.0, peak=5.0 / 61.0)}
FAULTS = {
    "depth returned as volume": T101Build(depth_as_volume=True),
    "period 120 s against 2 s data": T101Build(period_s=120.0),
    "outflow drawn from the lagged sensor": T101Build(outflow_from_lag=True),
    "boundary-zero reading offset by 5 mm": T101Build(boundary_zero_offset_m=0.005),
}


def _run_gates(build: T101Build) -> dict[str, GateResult]:
    params = parameters()
    delayed = parameters(sensor_lag_s=2.0)
    initial = {"level": jnp.asarray(INITIAL_LEVEL_M)}
    actions = {"P101_V": jnp.asarray(hidden_commands_v())}
    exogenous = {}
    rows = {"LT101": jnp.asarray(hidden_sensor_v())}
    key = jax.random.key(0)
    return {
        "G1": boundary_alignment(
            build, params, initial=initial, actions=actions, exogenous=exogenous, rows=rows, key=key
        ),
        "G2": heldout_error(
            build,
            params,
            initial=initial,
            actions=actions,
            exogenous=exogenous,
            rows=rows,
            thresholds=THRESHOLDS,
            key=key,
        ),
        "G3": batched_transition(
            build,
            params,
            initial=initial,
            actions=actions,
            exogenous=exogenous,
            key=key,
            lanes=2,
            changed_lane=1,
            change_index=CHANGED_INTERVAL,
            command="P101_V",
            delta=1.0,
            first_affected=FIRST_AFFECTED_BOUNDARY,
        ),
        "G4": inventory_closure(
            build,
            params,
            initial=initial,
            actions=actions,
            exogenous=exogenous,
            key=key,
            scopes={"T101.water": ("T101.inflow", "T101.outflow")},
            thresholds={"water": 1e-4},
        ),
        "G6": delay_isolation(
            build,
            params,
            delayed=delayed,
            sensor_paths=["T101.sensor.lag"],
            measurement_sensors=["LT101"],
            initial=initial,
            actions=actions,
            exogenous=exogenous,
            key=key,
            tolerance=G6_TOLERANCE,
        ),
    }


@functools.cache
def _gates(build: T101Build) -> dict[str, GateResult]:
    with jax.enable_x64(True):
        return _run_gates(build)


def _describe(result: GateResult) -> str:
    return f"{result.gate}: {result.verdict} ({result.reason})"


class TestReferenceBuildPasses:
    """The standalone reference build passes every gate the trial's scorer covers, with zero sensor lag."""

    @pytest.mark.parametrize("gate", ["G1", "G2", "G3", "G4", "G6"])
    def test_gate_passes_on_the_reference_build(self, gate: str) -> None:
        """Each gate reports PASS, not unavailable, when run on the unfaulted reference."""
        result = _gates(T101Build())[gate]

        assert result.verdict is Verdict.PASS, _describe(result)

    def test_boundary_alignment_scores_the_initial_boundary(self) -> None:
        """G1 evaluates all 181 boundaries, including the initial reading the trial scorer drops."""
        result = _gates(T101Build())["G1"]

        assert result.evaluated == 181, _describe(result)
        assert result.worst_case is not None

    def test_held_out_error_stays_well_inside_the_trial_limits(self) -> None:
        """G2 worst ratio to the 2 mm RMSE and 5 mm peak limits stays far below 1."""
        result = _gates(T101Build())["G2"]

        assert result.worst_case is not None and result.worst_case < 0.1, _describe(result)

    def test_lane_isolation_is_exact(self) -> None:
        """Changing one lane's command leaves every other lane within 1e-12."""
        result = _gates(T101Build())["G3"]

        assert result.worst_case is not None and result.worst_case <= 1e-12, _describe(result)


class TestInjectedFaultsAreRejected:
    """G7: the suite rejects each injected fault and accepts the reference."""

    def test_fault_suite_passes_with_every_fault_detected(self) -> None:
        """The G7 gate reports PASS when every fault yields a FAIL and the reference passes."""
        cases = [FaultCase(name, lambda build=build: list(_gates(build).values())) for name, build in FAULTS.items()]
        result = fault_injection(cases, reference=lambda: list(_gates(T101Build()).values()))

        assert result.verdict is Verdict.PASS, result.reason

    @pytest.mark.parametrize("name", list(FAULTS))
    def test_fault_produces_at_least_one_failing_gate(self, name: str) -> None:
        """Each named fault makes some gate FAIL on the faulted build."""
        failures = [result for result in _gates(FAULTS[name]).values() if result.verdict is Verdict.FAIL]

        assert failures, f"no gate rejected {name!r}"

    def test_lagged_outflow_is_caught_by_the_delay_gate(self) -> None:
        """Outflow drawn from the lagged sensor moves inventory when only the lag changes, so G6 fails."""
        result = _gates(FAULTS["outflow drawn from the lagged sensor"])["G6"]

        assert result.verdict is Verdict.FAIL, _describe(result)

    def test_boundary_zero_offset_is_caught_by_the_boundary_gate(self) -> None:
        """A 5 mm error only at the initial boundary fails G1, which scores that boundary."""
        result = _gates(FAULTS["boundary-zero reading offset by 5 mm"])["G1"]

        assert result.verdict is Verdict.FAIL, _describe(result)
