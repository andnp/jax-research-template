"""Fault injection over standalone pure-JAX builds: the gate suite must reject each fault and pass the reference."""

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.accounting import interval_accounting
from process_control.acceptance.batched import batched_transition
from process_control.acceptance.boundary import boundary_alignment
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.delay import delay_isolation
from process_control.acceptance.faults import (
    FaultMutation,
    fault_injection,
)
from process_control.acceptance.heldout import SensorThreshold, heldout_error
from process_control.acceptance.spill import spill_across_crossing

AREA_A = 2.0
AREA_B = 1.5
CAP_LEVEL_A = 0.2
CAP_VOLUME = AREA_A * CAP_LEVEL_A
INTERVAL_SECONDS = 2.0
SUBSTEPS = 100
HORIZON = 30
LEVEL_0 = 0.1
INFLOW_A = 72.0
INFLOW_B = 20.0
AMBIENT_B = 10.0
OUTLET_A = 36.0
OUTLET_B = 36.0
LAG_HOURS = 0.02
BOUNDARY_TOLERANCE = 1e-4
SENSOR_THRESHOLDS = {
    "lt_a": SensorThreshold("m", rmse=0.002, peak=0.005),
    "lt_b": SensorThreshold("m", rmse=0.002, peak=0.005),
}
SCOPES = {
    "tank_a.water": ("a.inflow", "a.outflow", "a.spill"),
    "tank_b.water": ("b.inflow", "b.outflow", "b.ambient"),
}


@dataclass(eq=False)
class TankPairBuild:
    """Two tanks, tank A with an overflow cap and a lagged level sensor; each knob injects one fault, defaults are correct."""

    interval_seconds: float = INTERVAL_SECONDS
    command_scale: float = 1.0
    flow_scale: float = 1.0
    lag_seconds_per_unit: float = 3600.0
    depth_as_volume: bool = False
    swap_sensors: bool = False
    outflow_from_lag: bool = False
    book_spill: bool = True
    hold_reports_held: bool = True

    sensor_units: Mapping[str, str] = field(
        init=False, compare=False, repr=False, default_factory=lambda: {"lt_a": "m", "lt_b": "m"}
    )
    transfer_units: Mapping[str, str] = field(
        init=False,
        compare=False,
        repr=False,
        default_factory=lambda: {
            "a.inflow": "m3",
            "a.outflow": "m3",
            "a.spill": "m3",
            "b.inflow": "m3",
            "b.outflow": "m3",
            "b.ambient": "m3",
        },
    )

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, ...]:
        level_a = initial["level_a"]
        return (AREA_A * level_a, AREA_B * initial["level_b"], level_a)

    def sensors(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        _, volume_b, lagged_a = state
        reading_a = AREA_A * lagged_a if self.depth_as_volume else lagged_a
        level_b = volume_b / AREA_B
        if self.swap_sensors:
            return {"lt_a": level_b, "lt_b": reading_a}
        return {"lt_a": reading_a, "lt_b": level_b}

    def inventories(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        return {"tank_a.water": state[0], "tank_b.water": state[1]}

    def compile(self, params: jax.Array):
        outlet_a = params[0] / 3600.0 * self.flow_scale
        outlet_b = params[1] / 3600.0
        tau = params[2] * self.lag_seconds_per_unit
        dt = self.interval_seconds / SUBSTEPS
        command_scale = self.command_scale
        outflow_from_lag = self.outflow_from_lag
        book_spill = self.book_spill
        hold_reports_held = self.hold_reports_held

        def transition(
            state: tuple[jax.Array, ...],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key
            volume_a, volume_b, lagged_a = state
            valid = jnp.isfinite(exogenous["ambient_b"])
            inflow_a = action["inflow_a"] * command_scale / 3600.0
            inflow_b = action["inflow_b"] / 3600.0
            ambient = exogenous["ambient_b"] / 3600.0
            zero = jnp.zeros(())

            def substep(
                carry: tuple[jax.Array, ...], _: None
            ) -> tuple[tuple[jax.Array, ...], None]:
                va, vb, lag, in_a, out_a_sum, spill_sum, in_b, out_b_sum, amb_sum = carry
                level_source = lag if outflow_from_lag else va / AREA_A
                out_a = outlet_a * jnp.sqrt(jnp.maximum(level_source, 0.0))
                out_b = outlet_b * jnp.sqrt(jnp.maximum(vb / AREA_B, 0.0))
                pre = va + dt * (inflow_a - out_a)
                spill = jnp.maximum(pre - CAP_VOLUME, 0.0)
                va_new = pre - spill
                vb_new = vb + dt * (inflow_b + ambient - out_b)
                lag_new = lag + dt * (va_new / AREA_A - lag) / tau
                totals = (
                    in_a + dt * inflow_a,
                    out_a_sum + dt * out_a,
                    spill_sum + spill,
                    in_b + dt * inflow_b,
                    out_b_sum + dt * out_b,
                    amb_sum + dt * ambient,
                )
                return (va_new, vb_new, lag_new, *totals), None

            init = (volume_a, volume_b, lagged_a, zero, zero, zero, zero, zero, zero)
            (va, vb, lag, in_a, out_a, spill, in_b, out_b, amb), _ = jax.lax.scan(substep, init, None, length=SUBSTEPS)

            state_out = (
                jnp.where(valid, va, volume_a),
                jnp.where(valid, vb, volume_b),
                jnp.where(valid, lag, lagged_a),
            )
            sensors = self.sensors(state_out)
            booked_spill = spill if book_spill else zero
            transfers = {
                "a.inflow": jnp.where(valid, in_a, zero),
                "a.outflow": -jnp.where(valid, out_a, zero),
                "a.spill": -jnp.where(valid, booked_spill, zero),
                "b.inflow": jnp.where(valid, in_b, zero),
                "b.outflow": -jnp.where(valid, out_b, zero),
                "b.ambient": jnp.where(valid, amb, zero),
            }
            status = {
                "held": jnp.logical_not(valid) if hold_reports_held else jnp.zeros((), dtype=bool),
                "sensors_valid": jnp.all(jnp.isfinite(jnp.stack([sensors["lt_a"], sensors["lt_b"]]))),
                "exogenous_valid": valid,
                "plant_valid": jnp.all(jnp.isfinite(jnp.stack(state_out))),
            }
            return Step(state=state_out, sensors=sensors, transfers=transfers, status=status)

        return transition


def _oracle(
    level_a0: float,
    level_b0: float,
    inflow_a: Sequence[float],
    inflow_b: Sequence[float],
    ambient: Sequence[float],
    *,
    outlet_a: float = OUTLET_A,
    outlet_b: float = OUTLET_B,
    lag_hours: float = LAG_HOURS,
) -> tuple[list[float], list[float], list[float]]:
    """Fine-step Euler integration of the two tanks in plain floats: lagged level A, level B, and spill per interval."""
    fine = 2000
    dt = INTERVAL_SECONDS / fine
    tau = lag_hours * 3600.0
    va, vb, lag = AREA_A * level_a0, AREA_B * level_b0, level_a0
    lagged, level_b_trace, spills = [lag], [level_b0], []
    for qa, qb, amb in zip(inflow_a, inflow_b, ambient, strict=True):
        spill = 0.0
        for _ in range(fine):
            out_a = outlet_a / 3600.0 * math.sqrt(max(va / AREA_A, 0.0))
            out_b = outlet_b / 3600.0 * math.sqrt(max(vb / AREA_B, 0.0))
            va_new = va + dt * (qa / 3600.0 - out_a)
            if va_new > CAP_VOLUME:
                spill += va_new - CAP_VOLUME
                va_new = CAP_VOLUME
            vb = vb + dt * ((qb + amb) / 3600.0 - out_b)
            va = va_new
            lag = lag + dt * (va / AREA_A - lag) / tau
        lagged.append(lag)
        level_b_trace.append(vb / AREA_B)
        spills.append(spill)
    return lagged, level_b_trace, spills


def _params(*, outlet_a: float = OUTLET_A, outlet_b: float = OUTLET_B, lag_hours: float = LAG_HOURS) -> ParameterVector:
    coordinates = (
        Coordinate("tank.a.outlet", outlet_a, "m3/h", 0.0, 3600.0, "test fixture"),
        Coordinate("tank.b.outlet", outlet_b, "m3/h", 0.0, 3600.0, "test fixture"),
        Coordinate("sensor.lag_a", lag_hours, "h", 0.0, 1.0, "test fixture"),
    )
    return ParameterVector(jnp.asarray([coordinate.value for coordinate in coordinates]), coordinates)


_PARAMS = _params()
_INITIAL = {"level_a": jnp.asarray(LEVEL_0), "level_b": jnp.asarray(LEVEL_0)}
_ACTIONS = {"inflow_a": jnp.full((HORIZON,), INFLOW_A), "inflow_b": jnp.full((HORIZON,), INFLOW_B)}
_EXOGENOUS = {"ambient_b": jnp.full((HORIZON,), AMBIENT_B)}
_NAN_EXOGENOUS = {"ambient_b": _EXOGENOUS["ambient_b"].at[5].set(jnp.nan)}
_KEY = jax.random.key(0)

_lagged, _level_b, _ = _oracle(LEVEL_0, LEVEL_0, [INFLOW_A] * HORIZON, [INFLOW_B] * HORIZON, [AMBIENT_B] * HORIZON)
_ROWS = {"lt_a": jnp.asarray(_lagged), "lt_b": jnp.asarray(_level_b)}

_CROSSING_INITIAL = {"level_a": jnp.asarray(0.195), "level_b": jnp.asarray(LEVEL_0)}
_CROSSING_SPILL = _oracle(0.195, LEVEL_0, [INFLOW_A], [INFLOW_B], [AMBIENT_B])[2][0]


def _g1(build: TankPairBuild) -> GateResult:
    return boundary_alignment(
        build, _PARAMS, initial=_INITIAL, actions=_ACTIONS, exogenous=_EXOGENOUS, rows=_ROWS, key=_KEY, tolerance=BOUNDARY_TOLERANCE
    )


def _g2(build: TankPairBuild) -> GateResult:
    return heldout_error(
        build, _PARAMS, initial=_INITIAL, actions=_ACTIONS, exogenous=_EXOGENOUS, rows=_ROWS, thresholds=SENSOR_THRESHOLDS, key=_KEY
    )


def _g3(build: TankPairBuild) -> GateResult:
    return batched_transition(
        build,
        _PARAMS,
        initial=_INITIAL,
        actions=_ACTIONS,
        exogenous=_EXOGENOUS,
        key=_KEY,
        lanes=2,
        changed_lane=1,
        change_index=0,
        command="inflow_a",
        delta=1.0,
        first_affected=1,
    )


def _g4(build: TankPairBuild) -> GateResult:
    return inventory_closure(
        build, _PARAMS, initial=_INITIAL, actions=_ACTIONS, exogenous=_EXOGENOUS, key=_KEY, scopes=SCOPES, thresholds={"water": 1e-4}
    )


def _g5(build: TankPairBuild) -> GateResult:
    return spill_across_crossing(
        build,
        _PARAMS,
        initial=_CROSSING_INITIAL,
        actions={"inflow_a": jnp.asarray([INFLOW_A]), "inflow_b": jnp.asarray([INFLOW_B])},
        exogenous={"ambient_b": jnp.asarray([AMBIENT_B])},
        key=_KEY,
        inventory="tank_a.water",
        transfer_keys=SCOPES["tank_a.water"],
        spill_key="a.spill",
        interval_range=(0, 1),
        expected_spills=(_CROSSING_SPILL,),
        threshold=0.002,
    )


def _g6(build: TankPairBuild) -> GateResult:
    return delay_isolation(
        build,
        _PARAMS,
        delayed=_params(lag_hours=2 * LAG_HOURS),
        sensor_paths=["sensor.lag_a"],
        measurement_sensors=["lt_a"],
        initial=_INITIAL,
        actions=_ACTIONS,
        exogenous=_EXOGENOUS,
        key=_KEY,
    )


def _g8(build: TankPairBuild) -> GateResult:
    return interval_accounting(
        build,
        _PARAMS,
        initial=_INITIAL,
        actions=_ACTIONS,
        exogenous=_NAN_EXOGENOUS,
        key=_KEY,
        always_changing=["lt_a", "lt_b"],
        motion_tolerances={"lt_a": 1e-12, "lt_b": 1e-12},
        plateau_intervals={},
    )


ALL_GATES = (_g1, _g2, _g3, _g4, _g5, _g6, _g8)


@functools.cache
def _run(build: TankPairBuild, gate: Callable[[TankPairBuild], GateResult]) -> GateResult:
    """Each (build, gate) pair runs once per test session; the suite reuses results across cases."""
    return gate(build)


def _reference_results(build: TankPairBuild) -> list[GateResult]:
    return [_run(build, gate) for gate in ALL_GATES]


def _fault(name: str, build: TankPairBuild) -> FaultMutation[TankPairBuild]:
    return FaultMutation(name, lambda _: build)


REFERENCE = TankPairBuild()
SWAPPED = TankPairBuild(swap_sensors=True)
FAULT_MUTATIONS = (
    _fault("depth returned as volume", TankPairBuild(depth_as_volume=True)),
    _fault("control period 120 s instead of 2 s", TankPairBuild(interval_seconds=120.0)),
    _fault("L/min used for m3/h", TankPairBuild(flow_scale=1000.0 / 60.0)),
    _fault("level sensors swapped", SWAPPED),
    _fault("command scaled 10x", TankPairBuild(command_scale=10.0)),
    _fault("sensor lag in seconds where hours expected", TankPairBuild(lag_seconds_per_unit=1.0)),
    _fault("outflow drawn from the lagged sensor", TankPairBuild(outflow_from_lag=True)),
    _fault("spill clipped without booking", TankPairBuild(book_spill=False)),
    _fault("hold reports held=False", TankPairBuild(hold_reports_held=False)),
)


def _suite(
    mutations: Sequence[FaultMutation[TankPairBuild]] = FAULT_MUTATIONS,
    reference: TankPairBuild = REFERENCE,
) -> GateResult:
    outcomes = {mutation.name: _reference_results(mutation.transform(reference)) for mutation in mutations}
    return fault_injection(mutations, reference=_reference_results(reference), outcomes=outcomes)


class TestStandaloneBuilds:
    def test_every_fault_is_detected_and_the_reference_passes(self) -> None:
        """All nine faults fail at least one gate and the unfaulted build passes every gate it is run against."""
        result = _suite()

        assert result.verdict is Verdict.PASS
        assert result.evaluated == len(FAULT_MUTATIONS) == 9
        assert result.reason == "all 9 faults detected and the reference build passes"

    def test_fault_that_only_an_untried_gate_would_catch_is_named_undetected(self) -> None:
        """Running only the batched-transition gate on the swapped-sensor build passes it, so G7 fails and names that fault."""
        mutation = _fault("level sensors swapped", SWAPPED)
        result = fault_injection(
            (mutation,),
            reference=_reference_results(REFERENCE),
            outcomes={mutation.name: [_g3(SWAPPED)]},
        )

        assert result.verdict is Verdict.FAIL
        assert result.reason == "undetected faults: level sensors swapped"

    def test_broken_reference_build_fails_the_reference_check(self) -> None:
        """A reference with a known spill defect fails G4 and G5, so the fault detections cannot be trusted."""
        result = _suite(reference=TankPairBuild(book_spill=False))

        assert result.verdict is Verdict.FAIL
        assert result.reason.startswith("reference build does not pass: G4 inventory closure (fail)")


def _result(verdict: Verdict) -> GateResult:
    return GateResult("synthetic", verdict, "", 0, 0, 0, 0, None, None)


def _identity_build(build: str) -> str:
    return build


class TestVerdictRules:
    def test_unavailable_gate_does_not_detect_a_fault(self) -> None:
        """An UNAVAILABLE result is not evidence that a fault was rejected."""
        mutation = FaultMutation[str]("missing evidence", _identity_build)

        result = fault_injection((mutation,), reference=[_result(Verdict.PASS)], outcomes={mutation.name: [_result(Verdict.UNAVAILABLE)]})

        assert result.verdict is Verdict.FAIL
        assert result.reason == "undetected faults: missing evidence"

    def test_fault_detected_by_any_one_of_its_gates_counts(self) -> None:
        """A fault is detected when at least one of its gate results fails, even if the others pass."""
        mutation = FaultMutation[str]("one of two", _identity_build)

        result = fault_injection(
            (mutation,),
            reference=[_result(Verdict.PASS)],
            outcomes={mutation.name: [_result(Verdict.PASS), _result(Verdict.FAIL)]},
        )

        assert result.verdict is Verdict.PASS
        assert result.evaluated == 1

    def test_reference_can_pass_with_unavailable_gates(self) -> None:
        """Unavailable gates do not block G7.

        Every available reference gate must still pass.
        """
        mutation = FaultMutation[str]("any", _identity_build)

        result = fault_injection(
            (mutation,),
            reference=[_result(Verdict.PASS), _result(Verdict.UNAVAILABLE)],
            outcomes={mutation.name: [_result(Verdict.FAIL)]},
        )

        assert result.verdict is Verdict.PASS
        assert result.reason == "all 1 faults detected and the reference build passes"

    def test_reference_with_only_unavailable_gates_fails(self) -> None:
        """G7 needs at least one available passing reference gate.

        Unavailable results alone cannot validate a fault suite.
        """
        mutation = FaultMutation[str]("any", _identity_build)

        result = fault_injection(
            (mutation,), reference=[_result(Verdict.UNAVAILABLE)], outcomes={mutation.name: [_result(Verdict.FAIL)]}
        )

        assert result.verdict is Verdict.FAIL
        assert result.reason == "reference build does not pass: no available gate results"

    def test_no_faults_is_unavailable(self) -> None:
        """A suite with no faults has nothing to prove and must not pass."""
        result = fault_injection((), reference=[_result(Verdict.PASS)], outcomes={})

        assert result.verdict is Verdict.UNAVAILABLE
        assert result.evaluated == 0

    def test_duplicate_fault_names_are_rejected(self) -> None:
        """Repeated names would collapse two faults into one entry in the verdict."""
        mutations = (
            FaultMutation[str]("same", _identity_build),
            FaultMutation[str]("same", _identity_build),
        )

        try:
            fault_injection(mutations, reference=[_result(Verdict.PASS)], outcomes={"same": [_result(Verdict.FAIL)]})
        except ValueError as error:
            assert "unique" in str(error)
        else:
            raise AssertionError("duplicate fault names were accepted")
