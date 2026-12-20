from collections.abc import Mapping
from typing import override

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance import Build, Coordinate, GateResult, ParameterVector, Step, Verdict
from process_control.acceptance.spill import spill_across_crossing

DT = 1.0
CAPACITY = 12.0
VOLUME_0 = 11.8
INFLOW = 0.5
ORACLE_SPILL = INFLOW * (DT - (CAPACITY - VOLUME_0) / INFLOW)
THRESHOLD = 0.002
INVENTORY = "tank.water"
SPILL = "tank.spill"
TRANSFER_KEYS = ("tank.water", "tank.spill")


class CrossingTank:
    """Pure-JAX tank that books spill from the exact crossing time; implements Build directly."""

    sensor_units: Mapping[str, str] = {"volume": "m3"}
    transfer_units: Mapping[str, str] = {"tank.water": "m3", "tank.spill": "m3"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> jax.Array:
        return initial["volume"]

    def integrate(self, volume: jax.Array, inflow: jax.Array, capacity: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the end volume and the spill, using the constant-rate crossing time."""
        crossing = jnp.clip((capacity - volume) / inflow, 0.0, DT)
        spill = inflow * (DT - crossing)
        return jnp.minimum(volume + inflow * DT, capacity), spill

    def transfers(self, inflow: jax.Array, spill: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": inflow * DT, "tank.spill": -spill}

    def compile(self, params: jax.Array):
        capacity = params[0]

        def transition(
            volume: jax.Array,
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del exogenous, key
            inflow = action["inflow"]
            new_volume, spill = self.integrate(volume, inflow, capacity)
            return Step(
                state=new_volume,
                sensors={"volume": new_volume},
                transfers=self.transfers(inflow, spill),
                status={
                    "held": jnp.array(False),
                    "sensors_valid": jnp.isfinite(new_volume),
                    "exogenous_valid": jnp.isfinite(inflow),
                    "plant_valid": jnp.array(True),
                },
            )

        return transition

    def inventories(self, state: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": state}

    def sensors(self, state: jax.Array) -> Mapping[str, jax.Array]:
        return {"volume": state}


class ClippingTank(CrossingTank):
    """Clips at capacity without booking the excess (Moss)."""

    @override
    def integrate(self, volume: jax.Array, inflow: jax.Array, capacity: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jnp.minimum(volume + inflow * DT, capacity), jnp.zeros_like(inflow)


class EndRateTank(CrossingTank):
    """Books the end-of-interval overflow rate times dt instead of the integral (Elm)."""

    @override
    def integrate(self, volume: jax.Array, inflow: jax.Array, capacity: jax.Array) -> tuple[jax.Array, jax.Array]:
        overflows = volume + inflow * DT > capacity
        return jnp.minimum(volume + inflow * DT, capacity), jnp.where(overflows, inflow * DT, 0.0)


class NoSpillKeyTank(CrossingTank):
    """Clips correctly but reports no spill transfer key."""

    @override
    def transfers(self, inflow: jax.Array, spill: jax.Array) -> dict[str, jax.Array]:
        return {"tank.water": inflow * DT}


def _params() -> ParameterVector:
    coordinate = Coordinate("tank.capacity", CAPACITY, "m3", 1.0, 100.0, "test fixture")
    return ParameterVector(jnp.array([CAPACITY]), (coordinate,))


def _run(build: Build, *, threshold: float = THRESHOLD) -> GateResult:
    return spill_across_crossing(
        build,
        _params(),
        initial={"volume": jnp.array(VOLUME_0)},
        actions={"inflow": jnp.full((1,), INFLOW)},
        exogenous={},
        key=jax.random.key(0),
        inventory=INVENTORY,
        transfer_keys=TRANSFER_KEYS,
        spill_key=SPILL,
        interval_range=(0, 1),
        threshold=threshold,
        expected_spills=(ORACLE_SPILL,),
    )


def test_oracle_matches_the_closed_form_spill() -> None:
    """The fixture's crossing at 0.4 min leaves 0.3 m3 of excess in the one-minute interval."""
    assert ORACLE_SPILL == pytest.approx(0.3)


def test_correct_crossing_build_passes_with_spill_and_closure() -> None:
    """Spill equals the integral of the excess after the crossing and the inventory closes."""
    result = _run(CrossingTank())

    assert result.verdict is Verdict.PASS
    assert result.evaluated == 1
    assert result.held == result.invalid == result.failed == 0
    assert result.worst_case is not None and result.worst_case < THRESHOLD


def test_cumulative_oracle_scores_the_stated_interval_range() -> None:
    """A cumulative spill oracle scores the sum across the stated half-open interval range."""
    result = spill_across_crossing(
        CrossingTank(),
        _params(),
        initial={"volume": jnp.array(VOLUME_0)},
        actions={"inflow": jnp.full((2,), INFLOW)},
        exogenous={},
        key=jax.random.key(0),
        inventory=INVENTORY,
        transfer_keys=TRANSFER_KEYS,
        spill_key=SPILL,
        interval_range=(4, 6),
        threshold=THRESHOLD,
        expected_total_spill=0.8,
    )

    assert result.verdict is Verdict.PASS
    assert result.evaluated == 2
    assert "intervals [4, 6)" in result.reason


def test_clipping_without_booking_spill_fails_closure() -> None:
    """Negative control: clipping at capacity with no spill leaves the inventory unclosed by 0.3 m3."""
    result = _run(ClippingTank())

    assert result.verdict is Verdict.FAIL
    assert result.worst_case is not None and result.worst_case > THRESHOLD
    assert "closure residual 0.3" in result.reason


def test_end_of_interval_overflow_rate_fails_spill_against_oracle() -> None:
    """Negative control: booking the end-rate overflow (0.5 m3) misses the 0.3 m3 oracle by 0.2 m3."""
    result = _run(EndRateTank())

    assert result.verdict is Verdict.FAIL
    assert result.worst_case is not None
    assert abs(result.worst_case - 0.2) < 1e-5
    assert "interval 0 spill 0.5 vs oracle 0.3" in result.reason


def test_build_without_a_spill_key_is_unavailable() -> None:
    """A build that never reports the spill transfer yields no verdict, not a pass."""
    result = _run(NoSpillKeyTank())

    assert result.verdict is Verdict.UNAVAILABLE
    assert result.evaluated == 0
    assert SPILL in result.reason


def test_non_finite_inflow_counts_as_invalid_and_fails() -> None:
    """A NaN inflow invalidates the interval so the gate cannot pass on a NaN spill."""
    result = spill_across_crossing(
        CrossingTank(),
        _params(),
        initial={"volume": jnp.array(VOLUME_0)},
        actions={"inflow": jnp.asarray([jnp.nan])},
        exogenous={},
        key=jax.random.key(0),
        inventory=INVENTORY,
        transfer_keys=TRANSFER_KEYS,
        spill_key=SPILL,
        interval_range=(0, 1),
        threshold=THRESHOLD,
        expected_spills=(ORACLE_SPILL,),
    )

    assert result.verdict is Verdict.FAIL
    assert result.invalid == 1
