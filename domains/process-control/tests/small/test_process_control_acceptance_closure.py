from collections.abc import Mapping
from typing import Literal

import jax
import jax.numpy as jnp
from process_control.acceptance import Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.closure import inventory_closure

DT = 1.0
SUBSTEPS = 20
SUB_DT = DT / SUBSTEPS
INTERVALS = 4
FEED = 1.0
FEED_TRACER = 2.0
CD_OUT_1 = 0.5
CD_OUT_2 = 0.4
CAPACITY_1 = 1.5
THRESHOLDS = {"water": 1e-4, "tracer": 0.01}
SCOPES = {
    "T1.water": ("T1.feed.water", "T1.out_T2.water", "T1.spill.water"),
    "T2.water": ("T2.in_T1.water", "T2.out.water"),
    "plant.water": ("T1.feed.water", "T1.spill.water", "T2.out.water"),
    "T1.tracer": ("T1.feed.tracer", "T1.out_T2.tracer", "T1.spill.tracer"),
    "T2.tracer": ("T2.in_T1.tracer", "T2.out.tracer"),
    "plant.tracer": ("T1.feed.tracer", "T1.spill.tracer", "T2.out.tracer"),
}
Fault = Literal["omitted_spill", "reversed_feed", "endpoint_outflow", "no_spill_key"]


class TwoTanks:
    """Two tanks in series with a tracer; each interval is integrated over fixed substeps and books exactly those steps.

    Outflow is cd*sqrt(volume). The ledger is the substep quadrature of the same left-point rule that advances the
    state, so a correct build closes to rounding. Each fault breaks one ledger entry and implements Build directly.
    """

    sensor_units: Mapping[str, str] = {"level1": "m3", "level2": "m3"}
    transfer_units: Mapping[str, str] = {
        "T1.feed.water": "m3",
        "T1.out_T2.water": "m3",
        "T1.spill.water": "m3",
        "T2.in_T1.water": "m3",
        "T2.out.water": "m3",
        "T1.feed.tracer": "kg",
        "T1.out_T2.tracer": "kg",
        "T1.spill.tracer": "kg",
        "T2.in_T1.tracer": "kg",
        "T2.out.tracer": "kg",
    }

    def __init__(self, fault: Fault | None = None) -> None:
        self.fault = fault

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, ...]:
        return initial["V1"], initial["V2"], initial["M1"], initial["M2"]

    def interval(
        self, state: tuple[jax.Array, ...], qin: jax.Array, cin: jax.Array, cd1: jax.Array, cd2: jax.Array, cap: jax.Array
    ) -> tuple[tuple[jax.Array, ...], dict[str, jax.Array]]:
        def substep(
            carry: tuple[jax.Array, ...], _: None
        ) -> tuple[tuple[jax.Array, ...], dict[str, jax.Array]]:
            v1, v2, m1, m2 = carry
            c1 = m1 / v1
            c2 = m2 / v2
            q12 = cd1 * jnp.sqrt(v1)
            q2 = cd2 * jnp.sqrt(v2)
            v1_next = v1 + SUB_DT * (qin - q12)
            over = jnp.maximum(v1_next - cap, 0.0)
            ledger = {
                "T1.feed.water": SUB_DT * qin,
                "T1.out_T2.water": -SUB_DT * q12,
                "T1.spill.water": -over,
                "T2.in_T1.water": SUB_DT * q12,
                "T2.out.water": -SUB_DT * q2,
                "T1.feed.tracer": SUB_DT * qin * cin,
                "T1.out_T2.tracer": -SUB_DT * q12 * c1,
                "T1.spill.tracer": -over * c1,
                "T2.in_T1.tracer": SUB_DT * q12 * c1,
                "T2.out.tracer": -SUB_DT * q2 * c2,
            }
            next_carry = (
                v1_next - over,
                v2 + SUB_DT * (q12 - q2),
                m1 + SUB_DT * (qin * cin - q12 * c1) - over * c1,
                m2 + SUB_DT * (q12 * c1 - q2 * c2),
            )
            return next_carry, ledger

        final, ledgers = jax.lax.scan(substep, state, None, length=SUBSTEPS)
        return final, {name: jnp.sum(values) for name, values in ledgers.items()}

    def compile(self, params: jax.Array):
        cd1, cd2, cap = params[0], params[1], params[2]

        def transition(
            state: tuple[jax.Array, ...],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            qin = action["feed"]
            cin = action["feed_tracer"]
            final, transfers = self.interval(state, qin, cin, cd1, cd2, cap)
            transfers = dict(transfers)
            if self.fault == "omitted_spill":
                transfers["T1.spill.water"] = jnp.zeros_like(transfers["T1.spill.water"])
                transfers["T1.spill.tracer"] = jnp.zeros_like(transfers["T1.spill.tracer"])
            if self.fault == "reversed_feed":
                transfers["T1.feed.water"] = -transfers["T1.feed.water"]
            if self.fault == "endpoint_outflow":
                q_end = cd1 * jnp.sqrt(final[0])
                transfers["T1.out_T2.water"] = -q_end * DT
                transfers["T2.in_T1.water"] = q_end * DT
            if self.fault == "no_spill_key":
                del transfers["T1.spill.water"]
            finite = jnp.isfinite(final[0]) & jnp.isfinite(final[1])
            return Step(
                state=final,
                sensors={"level1": final[0], "level2": final[1]},
                transfers=transfers,
                status={
                    "held": jnp.array(False),
                    "sensors_valid": finite,
                    "exogenous_valid": jnp.isfinite(qin) & jnp.isfinite(cin),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        v1, v2, m1, m2 = state
        return {
            "T1.water": v1,
            "T2.water": v2,
            "plant.water": v1 + v2,
            "T1.tracer": m1,
            "T2.tracer": m2,
            "plant.tracer": m1 + m2,
        }

    def sensors(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        return {"level1": state[0], "level2": state[1]}


def _params() -> ParameterVector:
    coordinates = (
        Coordinate("T1.outlet.cd", CD_OUT_1, "dimensionless", 0.1, 2.0, "test fixture; sqrt-law coefficient"),
        Coordinate("T2.outlet.cd", CD_OUT_2, "dimensionless", 0.1, 2.0, "test fixture; sqrt-law coefficient"),
        Coordinate("T1.capacity", CAPACITY_1, "m3", 1.0, 3.0, "test fixture"),
    )
    return ParameterVector(jnp.array([CD_OUT_1, CD_OUT_2, CAPACITY_1]), coordinates)


def _initial() -> dict[str, jax.Array]:
    return {"V1": jnp.array(1.0), "V2": jnp.array(1.0), "M1": jnp.array(0.5), "M2": jnp.array(0.5)}


def _actions(feed: jax.Array | None = None) -> dict[str, jax.Array]:
    feed_series = jnp.full(INTERVALS, FEED) if feed is None else feed
    return {"feed": feed_series, "feed_tracer": jnp.full(INTERVALS, FEED_TRACER)}


def _run(build: TwoTanks, *, scopes: Mapping[str, tuple[str, ...]] = SCOPES, feed: jax.Array | None = None) -> GateResult:
    return inventory_closure(
        build,
        _params(),
        initial=_initial(),
        actions=_actions(feed),
        exogenous={},
        key=jax.random.key(0),
        scopes=scopes,
        thresholds=THRESHOLDS,
    )


def test_correct_two_tank_build_closes_every_scope_and_basis() -> None:
    """The substep ledger matches the substep state update, so every scope closes to rounding."""
    result = _run(TwoTanks())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == INTERVALS * len(SCOPES)
    assert result.held == result.invalid == result.failed == 0
    assert result.worst_case is not None and result.worst_case < THRESHOLDS["water"]


def test_omitted_spill_term_fails_water_closure() -> None:
    """Negative control: the state clips and books spill but the ledger reports none, so water misses the spill."""
    result = _run(TwoTanks("omitted_spill"))

    assert result.verdict is Verdict.FAIL
    assert "water" in result.reason
    assert result.worst_case is not None and result.worst_case > THRESHOLDS["water"]


def test_reversed_feed_sign_fails_the_tank_one_scope() -> None:
    """Negative control: a reversed feed sign leaves twice the feed as unclosed water in tank one."""
    result = _run(TwoTanks("reversed_feed"))

    assert result.verdict is Verdict.FAIL
    assert "water" in result.reason
    assert result.worst_case is not None and result.worst_case > THRESHOLDS["water"]


def test_endpoint_rate_times_dt_fails_when_the_outflow_rate_changes() -> None:
    """Negative control (R-2 Elm error): the outflow rises over the interval, so endpoint rate times dt misses the integral."""
    result = _run(TwoTanks("endpoint_outflow"))

    assert result.verdict is Verdict.FAIL
    assert "water" in result.reason
    assert result.worst_case is not None and result.worst_case > THRESHOLDS["water"]


def test_plant_scope_that_counts_the_internal_transfer_fails() -> None:
    """Negative control: plant water includes the T1 to T2 outflow, which is internal and must cancel."""
    scopes = {**SCOPES, "plant.water": ("T1.feed.water", "T1.spill.water", "T2.out.water", "T1.out_T2.water")}

    result = _run(TwoTanks(), scopes=scopes)

    assert result.verdict is Verdict.FAIL
    assert "plant.water" in result.reason


def test_undeclared_spill_transfer_is_unavailable_with_the_key_named() -> None:
    """A build that reports no listed transfer gives no verdict, and the reason names the missing key."""
    result = _run(TwoTanks("no_spill_key"))

    assert result.verdict is Verdict.UNAVAILABLE
    assert result.evaluated == 0
    assert "T1.spill.water" in result.reason


def test_non_finite_feed_marks_intervals_invalid_and_fails() -> None:
    """A NaN feed invalidates the interval, so a NaN residual can never pass."""
    result = _run(TwoTanks(), feed=jnp.array([FEED, jnp.nan, FEED, FEED]))

    assert result.verdict is Verdict.FAIL
    assert result.invalid >= 1
