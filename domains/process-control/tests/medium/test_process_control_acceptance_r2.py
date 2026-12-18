"""R-2 recycle trial scored through the acceptance suite (ADR 008).

Oracle: the trial packet's generator (recycle-blind-32692e50 evaluator/generate.py, scipy solve_ivp split at the overflow
crossing; the packet's author/START.md gives the physics). The schedules are literal, so generation takes no seed.
Build under test: a pure-JAX reference that shares no code with the oracle. Plant-specific oracles stay beside the
suite in this module (ADR 008, open question 1).
"""

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple, override

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.batched import batched_transition
from process_control.acceptance.boundary import boundary_alignment
from process_control.acceptance.closure import inventory_closure
from process_control.acceptance.delay import delay_isolation
from process_control.acceptance.faults import FaultCase, fault_injection
from process_control.acceptance.heldout import SensorThreshold, heldout_error
from process_control.acceptance.spill import spill_across_crossing
from scipy.integrate import solve_ivp

# ---- Oracle (trial generator, ported) ----
GAIN_M3_PER_MIN = 0.3
CAPACITY_A = 12.0
PRODUCT_FLOW = 0.4
P12_FLOW = 0.8
MAX_RECYCLE = 0.5
MINUTES = 24
STATE_COLUMNS = ("VA_m3", "VB_m3", "massA_kg", "massB_kg", "LT11_one_sample_late_m", "LT12_m", "cumulative_spill_m3", "failed")


def _expand(parts: list[tuple[int, float, float, float]]) -> np.ndarray:
    return np.array([p for count, *p in parts for _ in range(count)], dtype=float)


HIDDEN_SCHEDULES = np.stack(
    [
        _expand([(6, 0.5, 0.7, 0.7), (6, 0.65, 1.8, 1.25), (6, 0.55, 0.1, 0.4), (6, 0.6, 1, 1)]),
        _expand([(4, 0.6, 0.2, 1), (7, 1.05, 2, 2), (5, 0.8, 0.4, 1.8), (8, 0.25, 1, 0.1)]),
        _expand([(5, 0.8, 0, 0), (6, 0.4, 2, 1.3), (7, 0.62, 1.2, 0.8), (6, 0.48, 0.5, 1.7)]),
    ]
)
"""Hidden schedules, shape (3, 24, 3); columns are fresh m3/min, feed kg/m3, command u."""


class _Minute(NamedTuple):
    a: float
    b: float
    net_a: float
    net_b: float
    recycle: float
    fresh: float
    feed: float


def _rhs(t: float, z: np.ndarray, spill_rate: float, minute: _Minute) -> list[float]:
    conc_a = z[0] / min(CAPACITY_A, minute.a + t * minute.net_a)
    conc_b = z[1] / (minute.b + t * minute.net_b)
    return [
        minute.fresh * minute.feed + minute.recycle * conc_b - (P12_FLOW + spill_rate) * conc_a,
        P12_FLOW * conc_a - (PRODUCT_FLOW + minute.recycle) * conc_b,
    ]


def trace(schedule: np.ndarray, gain: float = GAIN_M3_PER_MIN) -> np.ndarray:
    """Return (25, 8) rows of STATE_COLUMNS; tracer is integrated with scipy, split at the overflow crossing."""
    a, b, x, y, spilled = 10.0, 8.0, 10.0, 2.0, 0.0
    rows = [[a, b, x, y, 5.0, 4.0, spilled, 0.0]]
    for fresh, feed, command in schedule:
        recycle = min(MAX_RECYCLE, gain * command * math.sqrt(b / 8))
        net_a = fresh + recycle - P12_FLOW
        net_b = PRODUCT_FLOW - recycle
        stop = min(1.0, max(0.0, (CAPACITY_A - a) / net_a)) if net_a > 0 else 1.0
        minute = _Minute(a, b, net_a, net_b, recycle, fresh, feed)
        for start, end, spill_rate in ((0.0, stop, 0.0), (stop, 1.0, max(0.0, net_a))):
            if end > start:
                solution = solve_ivp(_rhs, (start, end), (x, y), args=(spill_rate, minute), rtol=1e-11, atol=1e-13)
                assert solution.success
                x, y = solution.y[:, -1]
        previous_a = a
        spilled += max(0.0, a + net_a - CAPACITY_A)
        a, b = min(CAPACITY_A, a + net_a), b + net_b
        rows.append([a, b, x, y, previous_a / 2, b / 2, spilled, 0.0])
    return np.array(rows)


def hidden_truth():
    """Oracle trajectories for HIDDEN_SCHEDULES, shape (3, 25, 8)."""
    return np.stack([trace(schedule) for schedule in HIDDEN_SCHEDULES])


# ---- Pure-JAX reference build (shares no code with the oracle) ----
AREA = 2.0
CAPACITY_A = 12.0
P12_FLOW = 0.8
PRODUCT_FLOW = 0.4
MAX_RECYCLE = 0.5
REFERENCE_VOLUME = 8.0
SUBSTEPS = 32
GAIN_PATH = "P21.gain"
LAG_PATH = "LT11.lag"


def parameters(*, delayed: bool, gain_m3_per_h: float = 18.0) -> ParameterVector:
    """Frozen vector: recycle gain (flow at u=1 and B=8 m3) and the one-sample LT-11 lag switch."""
    gain = Coordinate(GAIN_PATH, gain_m3_per_h, "m3/h", 0.0, 60.0, "trial evaluator 0.3 m3/min gain, frozen")
    lag = Coordinate(LAG_PATH, 1.0 if delayed else 0.0, "dimensionless", 0.0, 1.0, "trial packet: LT-11 one sample late")
    return ParameterVector(jnp.array([gain.value, lag.value]), (gain, lag))


class RecycleState(NamedTuple):
    volume_a: jax.Array
    volume_b: jax.Array
    mass_a: jax.Array
    mass_b: jax.Array
    lt11_reading: jax.Array


class RecycleBuild:
    """Reference recycle plant; subclasses override one physics hook to inject a fault."""

    sensor_units: Mapping[str, str] = {"LT11": "m", "LT12": "m"}
    transfer_units: Mapping[str, str] = {
        "A.water": "m3",
        "A.spill.water": "m3",
        "B.water": "m3",
        "plant.water": "m3",
        "A.tracer": "kg",
        "A.spill.tracer": "kg",
        "B.tracer": "kg",
        "plant.tracer": "kg",
    }

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> RecycleState:
        lag = params[1]
        volume_a = initial["A.water"]
        return RecycleState(
            volume_a=volume_a,
            volume_b=initial["B.water"],
            mass_a=initial["A.tracer"],
            mass_b=initial["B.tracer"],
            lt11_reading=((1.0 - lag) * volume_a + lag * volume_a) / AREA,
        )

    def recycle_flow(self, gain: jax.Array, command: jax.Array, volume_b: jax.Array) -> jax.Array:
        return jnp.clip(gain * command * jnp.sqrt(volume_b / REFERENCE_VOLUME), 0.0, MAX_RECYCLE)

    def water_spill(self, volume_a: jax.Array, net_a: jax.Array) -> jax.Array:
        return jnp.maximum(volume_a + net_a - CAPACITY_A, 0.0)

    def compile(self, params: jax.Array):
        gain = params[0] / 60.0
        lag = params[1]

        def transition(
            state: RecycleState,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key
            fresh, feed, command = exogenous["fresh"], exogenous["feed"], action["u"]
            volume_a, volume_b = state.volume_a, state.volume_b
            recycle = self.recycle_flow(gain, command, volume_b)
            net_a = fresh + recycle - P12_FLOW
            net_b = P12_FLOW - recycle - PRODUCT_FLOW
            spill_water = self.water_spill(volume_a, net_a)
            new_volume_a = jnp.minimum(CAPACITY_A, volume_a + net_a)
            new_volume_b = volume_b + net_b

            stop = jnp.where(net_a > 0.0, (CAPACITY_A - volume_a) / jnp.where(net_a > 0.0, net_a, 1.0), 1.0)
            stop = jnp.clip(stop, 0.0, 1.0)
            tracer = _integrate_tracer(
                state.mass_a,
                state.mass_b,
                volume_a,
                volume_b,
                net_a,
                net_b,
                recycle,
                fresh * feed,
                stop,
                overflow_rate=jnp.maximum(net_a, 0.0),
            )
            mass_a, mass_b, a_to_b, b_to_a, product, spilled_tracer = tracer

            new_state = RecycleState(
                volume_a=new_volume_a,
                volume_b=new_volume_b,
                mass_a=mass_a,
                mass_b=mass_b,
                lt11_reading=((1.0 - lag) * new_volume_a + lag * volume_a) / AREA,
            )
            fresh_tracer = fresh * feed
            transfers = {
                "A.water": net_a,
                "A.spill.water": -spill_water,
                "B.water": net_b,
                "plant.water": fresh - PRODUCT_FLOW,
                "A.tracer": fresh_tracer + b_to_a - a_to_b,
                "A.spill.tracer": -spilled_tracer,
                "B.tracer": a_to_b - b_to_a - product,
                "plant.tracer": fresh_tracer - product,
            }
            status = {
                "held": jnp.array(False),
                "sensors_valid": jnp.isfinite(new_state.lt11_reading) & jnp.isfinite(new_volume_b),
                "exogenous_valid": jnp.isfinite(fresh) & jnp.isfinite(feed) & jnp.isfinite(command),
                "plant_valid": jnp.isfinite(new_volume_a) & jnp.isfinite(new_volume_b) & jnp.isfinite(mass_a) & jnp.isfinite(mass_b),
            }
            return Step(
                state=new_state,
                sensors=self.sensors(new_state),
                transfers=transfers,
                status=status,
            )

        return transition

    def inventories(self, state: RecycleState) -> Mapping[str, jax.Array]:
        return {
            "A.water": state.volume_a,
            "B.water": state.volume_b,
            "plant.water": state.volume_a + state.volume_b,
            "A.tracer": state.mass_a,
            "B.tracer": state.mass_b,
            "plant.tracer": state.mass_a + state.mass_b,
        }

    def sensors(self, state: RecycleState) -> Mapping[str, jax.Array]:
        return {"LT11": state.lt11_reading, "LT12": state.volume_b / AREA}


def _integrate_tracer(
    mass_a: jax.Array,
    mass_b: jax.Array,
    volume_a: jax.Array,
    volume_b: jax.Array,
    net_a: jax.Array,
    net_b: jax.Array,
    recycle: jax.Array,
    fresh_tracer: jax.Array,
    stop: jax.Array,
    *,
    overflow_rate: jax.Array,
) -> tuple[jax.Array, ...]:
    """RK4 over one minute in two segments split at the crossing; returns end masses and integrated flows.

    Flows are integrated in the same stages as the masses, so the transfer ledger closes against the state.
    """
    h_free = stop / SUBSTEPS
    h_full = (1.0 - stop) / SUBSTEPS

    def rhs(t: jax.Array, z: jax.Array, spill_on: jax.Array) -> jax.Array:
        conc_a = z[0] / jnp.minimum(CAPACITY_A, volume_a + t * net_a)
        conc_b = z[1] / (volume_b + t * net_b)
        spill_rate = spill_on * overflow_rate
        return jnp.stack(
            [
                fresh_tracer + recycle * conc_b - (P12_FLOW + spill_rate) * conc_a,
                P12_FLOW * conc_a - (PRODUCT_FLOW + recycle) * conc_b,
                P12_FLOW * conc_a,
                recycle * conc_b,
                PRODUCT_FLOW * conc_b,
                spill_rate * conc_a,
            ]
        )

    indices = jnp.arange(2 * SUBSTEPS)
    in_full = (indices >= SUBSTEPS).astype(stop.dtype)
    starts = jnp.where(in_full > 0, stop + (indices - SUBSTEPS) * h_full, indices * h_free)
    widths = jnp.where(in_full > 0, h_full, h_free)

    def advance(z: jax.Array, inputs: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        start, width, spill_on = inputs
        k1 = rhs(start, z, spill_on)
        k2 = rhs(start + 0.5 * width, z + 0.5 * width * k1, spill_on)
        k3 = rhs(start + 0.5 * width, z + 0.5 * width * k2, spill_on)
        k4 = rhs(start + width, z + width * k3, spill_on)
        return z + width / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

    initial = jnp.stack([mass_a, mass_b, *([jnp.zeros_like(mass_a)] * 4)])
    end, _ = jax.lax.scan(advance, initial, (starts, widths, in_full))
    return tuple(end[i] for i in range(6))


# ---- Gates ----
TRUTH = hidden_truth()
SCHEDULES = HIDDEN_SCHEDULES
CASES = (0, 1, 2)
SCORED_CASE = 1
CROSSING_INTERVAL = 6
THRESHOLDS = {
    "LT11": SensorThreshold("m", rmse=0.002, peak=0.002),
    "LT12": SensorThreshold("m", rmse=0.002, peak=0.002),
}
CLOSURE_THRESHOLDS = {"water": 1e-4, "tracer": 0.01}
CLOSURE_SCOPES = {
    "A.water": ("A.water", "A.spill.water"),
    "B.water": ("B.water",),
    "plant.water": ("plant.water", "A.spill.water"),
    "A.tracer": ("A.tracer", "A.spill.tracer"),
    "B.tracer": ("B.tracer",),
    "plant.tracer": ("plant.tracer", "A.spill.tracer"),
}


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64(True):
        yield


def _initial() -> dict[str, jax.Array]:
    return {
        "A.water": jnp.array(10.0),
        "B.water": jnp.array(8.0),
        "A.tracer": jnp.array(10.0),
        "B.tracer": jnp.array(2.0),
    }


def _actions(case: int) -> dict[str, jax.Array]:
    return {"u": jnp.asarray(SCHEDULES[case, :, 2])}


def _exogenous(case: int) -> dict[str, jax.Array]:
    return {"fresh": jnp.asarray(SCHEDULES[case, :, 0]), "feed": jnp.asarray(SCHEDULES[case, :, 1])}


def _rows(case: int, *, delayed: bool) -> dict[str, jax.Array]:
    """Recorded LT-11 and LT-12 rows; LT-11 is one sample late when delayed, otherwise the current depth."""
    level_a = TRUTH[case, :, 4] if delayed else TRUTH[case, :, 0] / AREA
    return {"LT11": jnp.asarray(level_a), "LT12": jnp.asarray(TRUTH[case, :, 5])}


def _key() -> jax.Array:
    return jax.random.PRNGKey(0)


def _battery(build: RecycleBuild, case: int, *, delayed: bool) -> list[GateResult]:
    """G1-G4 and G6 for one schedule and arm; G5 at the crossing interval of the scored schedule."""
    params = parameters(delayed=delayed)
    results = [
        boundary_alignment(
            build,
            params,
            initial=_initial(),
            actions=_actions(case),
            exogenous=_exogenous(case),
            rows=_rows(case, delayed=delayed),
            key=_key(),
        ),
        heldout_error(
            build,
            params,
            initial=_initial(),
            actions=_actions(case),
            exogenous=_exogenous(case),
            rows=_rows(case, delayed=delayed),
            thresholds=THRESHOLDS,
            key=_key(),
        ),
        inventory_closure(
            build,
            params,
            initial=_initial(),
            actions=_actions(case),
            exogenous=_exogenous(case),
            key=_key(),
            scopes=CLOSURE_SCOPES,
            thresholds=CLOSURE_THRESHOLDS,
        ),
        delay_isolation(
            build,
            parameters(delayed=True),
            delayed=parameters(delayed=False),
            sensor_paths=[LAG_PATH],
            measurement_sensors=["LT11", "LT12"],
            initial=_initial(),
            actions=_actions(case),
            exogenous=_exogenous(case),
            key=_key(),
        ),
    ]
    return results


def _crossing(build: RecycleBuild) -> GateResult:
    """G5 for the scored schedule's interval that crosses capacity partway through the minute."""
    before = TRUTH[SCORED_CASE, CROSSING_INTERVAL]
    after = TRUTH[SCORED_CASE, CROSSING_INTERVAL + 1]
    initial = {
        "A.water": jnp.array(before[0]),
        "B.water": jnp.array(before[1]),
        "A.tracer": jnp.array(before[2]),
        "B.tracer": jnp.array(before[3]),
    }
    return spill_across_crossing(
        build,
        parameters(delayed=True),
        initial=initial,
        action={"u": jnp.array(SCHEDULES[SCORED_CASE, CROSSING_INTERVAL, 2])},
        exogenous={
            "fresh": jnp.array(SCHEDULES[SCORED_CASE, CROSSING_INTERVAL, 0]),
            "feed": jnp.array(SCHEDULES[SCORED_CASE, CROSSING_INTERVAL, 1]),
        },
        key=_key(),
        inventory="A.water",
        transfer_keys=("A.water", "A.spill.water"),
        spill_key="A.spill.water",
        expected_spill=float(after[6] - before[6]),
        threshold=1e-4,
    )


def _suite(build: RecycleBuild) -> list[GateResult]:
    """Every gate the R-2 build is scored on, for the scored schedule with the delayed LT-11 arm."""
    results = _battery(build, SCORED_CASE, delayed=True)
    results.append(_crossing(build))
    results.append(
        batched_transition(
            build,
            parameters(delayed=True),
            initial=_initial(),
            actions=_actions(SCORED_CASE),
            exogenous=_exogenous(SCORED_CASE),
            key=_key(),
            lanes=2,
            changed_lane=1,
            change_index=2,
            command="u",
            delta=0.2,
            first_affected=3,
        )
    )
    return results


class _SwappedLevels(RecycleBuild):
    """Reports LT-11 and LT-12 with each other's depth."""

    @override
    def sensors(self, state: RecycleState) -> Mapping[str, jax.Array]:
        readings = super().sensors(state)
        return {"LT11": readings["LT12"], "LT12": readings["LT11"]}


class _EndpointSpill(RecycleBuild):
    """Books the full minute's overflow rate whenever A ends above capacity (the Elm error)."""

    @override
    def water_spill(self, volume_a: jax.Array, net_a: jax.Array) -> jax.Array:
        return jnp.where(volume_a + net_a > CAPACITY_A, net_a, 0.0)


class _ReversedRecycle(RecycleBuild):
    """Pumps recycle from A to B instead of B to A."""

    @override
    def recycle_flow(self, gain: jax.Array, command: jax.Array, volume_b: jax.Array) -> jax.Array:
        return -super().recycle_flow(gain, command, volume_b)


def _failures(results: Sequence[GateResult]) -> list[str]:
    return [result.gate for result in results if result.verdict is Verdict.FAIL]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("delayed", [True, False], ids=["lt11_delayed", "lt11_immediate"])
def test_boundary_alignment_matches_recorded_rows(case: int, delayed: bool) -> None:
    result = _battery(RecycleBuild(), case, delayed=delayed)[0]
    assert result.verdict is Verdict.PASS, result.reason
    assert result.evaluated == 25


@pytest.mark.parametrize("case", CASES)
def test_held_out_error_is_within_level_limits_on_delayed_arm(case: int) -> None:
    result = _battery(RecycleBuild(), case, delayed=True)[1]
    assert result.verdict is Verdict.PASS, result.reason
    assert result.worst_case is not None
    assert result.worst_case <= 1.0


@pytest.mark.parametrize("case", CASES)
def test_held_out_error_is_within_level_limits_on_immediate_arm(case: int) -> None:
    result = _battery(RecycleBuild(), case, delayed=False)[1]
    assert result.verdict is Verdict.PASS, result.reason
    assert result.worst_case is not None
    assert result.worst_case <= 1.0


@pytest.mark.parametrize("case", CASES)
def test_inventory_closure_passes_per_vessel_and_plant(case: int) -> None:
    result = _battery(RecycleBuild(), case, delayed=True)[2]
    assert result.verdict is Verdict.PASS, result.reason


def test_mid_interval_crossing_books_spill_after_the_crossing() -> None:
    result = _crossing(RecycleBuild())
    assert result.verdict is Verdict.PASS, result.reason


@pytest.mark.parametrize("case", CASES)
def test_sensor_delay_leaves_physical_quantities_unchanged(case: int) -> None:
    result = _battery(RecycleBuild(), case, delayed=True)[3]
    assert result.verdict is Verdict.PASS, result.reason


def test_batched_transition_isolates_lanes_and_lands_on_the_first_affected_boundary() -> None:
    result = _suite(RecycleBuild())[-1]
    assert result.verdict is Verdict.PASS, result.reason


def test_reference_build_tracks_oracle_masses_and_levels() -> None:
    build = RecycleBuild()
    params = parameters(delayed=True)
    closure_truth = TRUTH[SCORED_CASE]
    transition = build.compile(params.values)
    state = build.initial_state(params.values, _initial())
    masses = []
    for k in range(closure_truth.shape[0] - 1):
        step = transition(
            state,
            {"u": jnp.array(SCHEDULES[SCORED_CASE, k, 2])},
            {"fresh": jnp.array(SCHEDULES[SCORED_CASE, k, 0]), "feed": jnp.array(SCHEDULES[SCORED_CASE, k, 1])},
            _key(),
        )
        state = step.state
        masses.append(np.asarray([build.inventories(state)[name] for name in ("A.tracer", "B.tracer")]))
    masses = np.asarray(masses)
    assert np.max(np.abs(masses - closure_truth[1:, 2:4])) <= 0.01


def test_fault_injection_rejects_every_seeded_fault() -> None:
    cases = [
        FaultCase("LT11 and LT12 swapped", lambda: _suite(_SwappedLevels())),
        FaultCase("endpoint-rate spill (Elm)", lambda: _suite(_EndpointSpill())),
        FaultCase("reversed recycle sign", lambda: _suite(_ReversedRecycle())),
    ]
    result = fault_injection(cases, reference=lambda: _suite(RecycleBuild()))
    assert result.verdict is Verdict.PASS, result.reason
