"""R-2 recycle trial authored with SDK equipment and scored through the acceptance suite (ADR 008).

Oracle: the trial packet's generator (recycle-blind-32692e50 evaluator/generate.py, scipy solve_ivp split at the overflow
crossing; the packet's brief gives the physics). The schedules are literal, so generation takes no seed.
Build under test: the plant declared with `Plant`, bound with `Plant.bind` and adapted by `BoundModelBuild`; it shares no
code with the oracle.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_control.acceptance import (
    AcceptanceConfig,
    AcceptanceReport,
    AccountingInput,
    BatchedInput,
    BoundaryInput,
    ClosureInput,
    DelayInput,
    FaultCase,
    FaultInput,
    GateResult,
    HeldoutInput,
    SensorThreshold,
    SpillInput,
    Verdict,
    run_acceptance,
)
from process_control.acceptance.bound_model import BoundModelBuild, InventorySpec, InventoryTerm, TransferRoute
from process_control.authoring import (
    Action,
    Equipment,
    EquipmentPort,
    Exogenous,
    Fitted,
    Measurement,
    Plant,
    Setting,
    Transfer,
    TransferTiming,
    convert_unit,
)
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import PrescribedContext
from process_control.flowsheet import Port
from process_control.integration_policy import finite_only_policy
from process_control.inventory import HoldupState
from process_control.measurements import ScaleReference, StateReference, port_component_reference
from process_control.model import Params
from process_control.sensors.dead_time import DeadTimeParams, DeadTimeSensor
from process_control.streams import Stream
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, OverflowLaw, ThrottledDraw, ThrottledDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry
from scipy.integrate import solve_ivp

# ---- Oracle (trial generator, ported) ----
GAIN_M3_PER_MIN = 0.3
CAPACITY_A = 12.0
PRODUCT_FLOW = 0.4
P12_FLOW = 0.8
MAX_RECYCLE = 0.5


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
    """Return (25, 8) rows: VA, VB, massA, massB, LT-11 one sample late, LT-12, cumulative spill, failed."""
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



# ---- SDK build ----
AREA_M2 = 2.0
REFERENCE_HEAD_M = 4.0
INTERVAL_S = 60.0
TEMPERATURE_K = 293.15
PRESSURE_PA = 101_325.0
SUBSTEPS = 8
PER_MINUTE = float(convert_unit(1.0, "h", "min"))
"""Converts the brief's m3/min flows to the kernel's m3/h."""
SCHEMA = ComponentSchema(("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.SPECIES, "conservative tracer"),))


@dataclass(frozen=True)
class Fault:
    """An authoring mistake; each field departs from the trial's P&ID or units in one place."""

    swapped_levels: bool = False
    feed_unit: str = "kg/m3"
    recycle_from_a: bool = False
    no_overflow: bool = False


def _vessel(inlets: tuple[str, ...], draws: tuple[str, ...], *, held: bool, overflow: bool = False) -> VariableHoldup:
    return VariableHoldup(
        SCHEMA,
        inlets=inlets,
        draws=(*draws, "recycle") if held else draws,
        overflow="spill" if overflow else None,
        overflow_law=OverflowLaw.CAPACITY if overflow else OverflowLaw.WEIR,
        held_draw_laws={"recycle": ThrottledDraw()} if held else {},
        context=PrescribedContext(pressure_pa=PRESSURE_PA),
    )


def _vessel_params(*, held: bool, capacity_m3: float | None = None) -> HoldupParams:
    recycle = ThrottledDrawParams(
        coefficient=Fitted(
            0.5, bounds=(0.0, 2.0), unit="dimensionless",
            source="R-2 historian fit: fraction of the 0.5 m3/min rated recycle at u = 1 and B = 8 m3",
        ),
        rated_flow_m3_per_s=MAX_RECYCLE / 60.0,
        reference_head_m=REFERENCE_HEAD_M,
    )
    return HoldupParams(
        v_min_m3=0.0, geometry=PrismaticGeometry(AREA_M2), capacity_m3=capacity_m3, draw_law_params={"recycle": recycle} if held else {}
    )


def _level(name: str, vessel: str, delay: DeadTimeParams) -> Measurement:
    depth = ScaleReference(StateReference(vessel, ("volume_m3",)), 1.0 / AREA_M2)
    return Measurement(name, depth, "m", 0.0, 10.0, DeadTimeSensor(2), delay)


def plant(fault: Fault = Fault()) -> Plant:
    """FT-11 fresh feed into A; P-12 from A to B; product from B; P-21 recycle B to A set each minute; A spills at 12 m3."""
    source, target = ("A", "B") if fault.recycle_from_a else ("B", "A")
    overflow = not fault.no_overflow
    vessel_a = _vessel(("fresh",) if fault.recycle_from_a else ("fresh", "recycle"), ("p12",), held=fault.recycle_from_a, overflow=overflow)
    vessel_b = _vessel(("p12", "recycle") if fault.recycle_from_a else ("p12",), ("product",), held=not fault.recycle_from_a)
    ambient = Setting(TEMPERATURE_K, "K")
    recycle_command = {"u_recycle": Action("u", "dimensionless", 0.0, 2.0)}
    equipment = (
        Equipment(
            "FT11", FeedSource(SCHEMA, TEMPERATURE_K, PRESSURE_PA), None, finite_only_policy(),
            {"flow": Exogenous("fresh", "m3/h", 0.0, 2.0 * PER_MINUTE), "components": Exogenous("feed", fault.feed_unit, 0.0, 2.0e3)},
        ),
        Equipment(
            "A", vessel_a, _vessel_params(held=fault.recycle_from_a, capacity_m3=CAPACITY_A if overflow else None), holdup_policy(vessel_a),
            {"q_p12": Setting(P12_FLOW * PER_MINUTE, "m3/h"), "temperature_k": ambient, **(recycle_command if fault.recycle_from_a else {})},
        ),
        Equipment(
            "B", vessel_b, _vessel_params(held=not fault.recycle_from_a), holdup_policy(vessel_b),
            {"q_product": Setting(PRODUCT_FLOW * PER_MINUTE, "m3/h"), "temperature_k": ambient, **({} if fault.recycle_from_a else recycle_command)},
        ),
    )
    lt11_delay = DeadTimeParams(
        Fitted(float(convert_unit(INTERVAL_S, "s", "h")), bounds=(0.0, float(convert_unit(2 * INTERVAL_S, "s", "h"))), unit="h",
               source="R-2 brief: LT-11 reports A depth one sample late")
    )
    level_a, level_b = ("B", "A") if fault.swapped_levels else ("A", "B")
    outlets = {"fresh": Port("FT11", "out"), "p12": Port("A", "p12"), "recycle": Port(source, "recycle"), "product": Port("B", "product")}
    if overflow:
        outlets["spill"] = Port("A", "spill")
    return Plant(
        equipment=equipment,
        transfers=(
            Transfer(EquipmentPort("FT11", "out"), EquipmentPort("A", "fresh")),
            Transfer(EquipmentPort("A", "p12"), EquipmentPort("B", "p12")),
            Transfer(EquipmentPort(source, "recycle"), EquipmentPort(target, "recycle"), TransferTiming.INTERVAL_START),
        ),
        inlets={},
        outlets={"product": EquipmentPort("B", "product"), **({"spill": EquipmentPort("A", "spill")} if overflow else {})},
        measurements=(
            _level("LT11", level_a, lt11_delay),
            _level("LT12", level_b, DeadTimeParams(0.0)),
            Measurement("CA", port_component_reference(Port("A", "p12"), "tracer"), "kg/m3", 0.0, 2.0e3),
            Measurement("CB", port_component_reference(Port("B", "product"), "tracer"), "kg/m3", 0.0, 2.0e3),
        ),
        ledgers=tuple(liquid_transfer_ledger(name, port, SCHEMA) for name, port in outlets.items()),
    )


def _initial_state(params: Params, inlets: Mapping[str, Stream]) -> Mapping[str, object]:
    del params, inlets
    return {"A": HoldupState(jnp.asarray(10.0), jnp.asarray((10.0,))), "B": HoldupState(jnp.asarray(8.0), jnp.asarray((2.0,)))}


def build(fault: Fault = Fault()) -> BoundModelBuild:
    """Bind the authored plant and route its ledgers to per-vessel and plant transfers for the suite."""
    authored = plant(fault)
    model = authored.bind((INTERVAL_S, "s"), SUBSTEPS, _initial_state)
    into_a, out_of_b = ("-", "+") if fault.recycle_from_a else ("+", "-")
    vessels = {"A": ("+fresh", f"{into_a}recycle", "-p12", *(() if fault.no_overflow else ("-spill",))), "B": ("+p12", f"{out_of_b}recycle", "-product")}
    routes = tuple(
        TransferRoute(term[1:], rate, f"{vessel}.{term[1:]}.{basis}", -1.0 if term[0] == "-" else 1.0, unit)
        for vessel, terms in vessels.items()
        for term in terms
        for rate, basis, unit in (("volume", "water", "m3"), ("tracer", "tracer", "kg"))
    )
    inventories = {}
    for basis, path, unit, index in (("water", "volume_m3", "m3", None), ("tracer", "amount_coordinates", "kg", 0)):
        terms = {vessel: InventoryTerm(f"{vessel}.{path}", index=index) for vessel in ("A", "B")}
        inventories |= {f"{vessel}.{basis}": InventorySpec(unit, (term,)) for vessel, term in terms.items()}
        inventories[f"plant.{basis}"] = InventorySpec(unit, tuple(terms.values()))
    return BoundModelBuild(
        model,
        authored.parameter_space(),
        initial_exogenous={"fresh": jnp.asarray(0.0), "feed": jnp.asarray(0.0)},
        inventory_specs=inventories,
        transfer_routes=routes,
    )


# ---- Gates ----
SCORED_CASE = 1
CROSSING_INTERVAL = 6
TRUTH = np.stack([trace(schedule) for schedule in HIDDEN_SCHEDULES])
LEVEL = SensorThreshold("m", rmse=0.002, peak=0.002)
CONCENTRATION = SensorThreshold("kg/m3", rmse=0.0008, peak=0.0008)
"""The trial's 0.01 kg tracer limit per tank over at most 12 m3."""


def _initial(row: np.ndarray) -> dict[str, jax.Array]:
    return {
        "A.volume_m3": jnp.asarray(row[0]),
        "A.amount_coordinates": jnp.asarray(row[2:3]),
        "B.volume_m3": jnp.asarray(row[1]),
        "B.amount_coordinates": jnp.asarray(row[3:4]),
    }


def _exogenous(schedule: np.ndarray, feed_unit: str) -> dict[str, jax.Array]:
    """The brief's m3/min fresh flow and kg/m3 feed, expressed in the units the plant declares."""
    return {"fresh": jnp.asarray(schedule[..., 0] * PER_MINUTE), "feed": convert_unit(jnp.asarray(schedule[..., 1]), "kg/m3", feed_unit)}


def _rows(case: int) -> dict[str, jax.Array]:
    truth = TRUTH[case]
    return {
        "LT11": jnp.asarray(truth[:, 4]),
        "LT12": jnp.asarray(truth[:, 5]),
        "CA": jnp.asarray(truth[:, 2] / truth[:, 0]),
        "CB": jnp.asarray(truth[:, 3] / truth[:, 1]),
    }


def _scopes(keys: Sequence[str]) -> dict[str, tuple[str, ...]]:
    scopes = {}
    for basis in ("water", "tracer"):
        for vessel in ("A", "B"):
            scopes[f"{vessel}.{basis}"] = tuple(key for key in keys if key.startswith(f"{vessel}.") and key.endswith(basis))
        scopes[f"plant.{basis}"] = tuple(key for key in keys if key.endswith(basis) and key.split(".")[1] in ("fresh", "spill", "product"))
    return scopes


def _config(fault: Fault = Fault(), case: int = SCORED_CASE, faults: FaultInput | None = None) -> AcceptanceConfig:
    """Every gate input for one hidden schedule: the true gain, LT-11 one sample late, G6 against an immediate LT-11."""
    built = build(fault)
    params = built.parameter_vector()
    values = params.values.at[0].set(GAIN_M3_PER_MIN / MAX_RECYCLE)
    params = replace(params, values=values)
    immediate = replace(params, values=values.at[1].set(0.0))
    schedule = HIDDEN_SCHEDULES[case]
    rows = _rows(case)
    scopes = _scopes(tuple(built.transfer_units))
    before, after = TRUTH[SCORED_CASE, CROSSING_INTERVAL], TRUTH[SCORED_CASE, CROSSING_INTERVAL + 1]
    crossing = HIDDEN_SCHEDULES[SCORED_CASE, CROSSING_INTERVAL]
    spill = None
    if not fault.no_overflow:
        spill = SpillInput(
            initial=_initial(before),
            action={"u": jnp.asarray(crossing[2])},
            exogenous=_exogenous(crossing, fault.feed_unit),
            inventory="A.water",
            transfer_keys=scopes["A.water"],
            spill_key="A.spill.water",
            expected_spill=float(after[6] - before[6]),
            threshold=1e-4,
        )
    return AcceptanceConfig(
        build=built,
        params=params,
        initial=_initial(TRUTH[case, 0]),
        actions={"u": jnp.asarray(schedule[:, 2])},
        exogenous=_exogenous(schedule, fault.feed_unit),
        key=jax.random.key(0),
        boundary=BoundaryInput(rows=rows, tolerance=1e-4),
        heldout=HeldoutInput(rows=rows, thresholds={"LT11": LEVEL, "LT12": LEVEL, "CA": CONCENTRATION, "CB": CONCENTRATION}),
        batched=BatchedInput(2, 1, 2, "u", 0.2, 3),
        closure=ClosureInput(scopes, {"water": 1e-4, "tracer": 1e-4}),
        spill=spill,
        delay=DelayInput(delayed=immediate, sensor_paths=(params.coordinates[1].path,), measurement_sensors=("LT11",)),
        accounting=AccountingInput(always_changing=("CA", "CB")),
        faults=faults,
    )


FAULTS = {
    "LT-11 and LT-12 on each other's vessel": Fault(swapped_levels=True),
    "feed tracer declared in g/m3": Fault(feed_unit="g/m3"),
    "recycle pumped from A to B": Fault(recycle_from_a=True),
    "A without its overflow": Fault(no_overflow=True),
}


def _faulted(fault: Fault) -> tuple[GateResult, ...]:
    """The data and conservation gates on a faulted plant; lane, delay and accounting gates are left to the reference."""
    return run_acceptance(replace(_config(fault), batched=None, delay=None, accounting=None)).results


@pytest.fixture(scope="module")
def acceptance_report() -> AcceptanceReport:
    """Score the authored plant once; G7 rebuilds the same declaration under each authoring fault."""
    cases = tuple(FaultCase(name, partial(_faulted, fault)) for name, fault in FAULTS.items())
    with jax.enable_x64(True):
        return run_acceptance(_config(faults=FaultInput(cases)))


def test_authored_plant_passes_every_gate(acceptance_report: AcceptanceReport) -> None:
    """The SDK plant passes G1-G8 against the independent generator on the scored schedule."""
    assert acceptance_report.verdict is Verdict.PASS, acceptance_report.to_markdown()


@pytest.mark.parametrize("case", [0, 2])
def test_other_hidden_schedules_track_the_generator(case: int) -> None:
    """The unscored schedules meet the same boundary and held-out limits."""
    with jax.enable_x64(True):
        config = replace(_config(case=case), batched=None, closure=None, spill=None, delay=None, accounting=None)
        results = {result.gate.split()[0]: result for result in run_acceptance(config).results}

    assert results["G1"].verdict is Verdict.PASS, results["G1"].reason
    assert results["G2"].verdict is Verdict.PASS, results["G2"].reason


def test_recycle_coefficient_and_lt11_delay_are_declared_where_they_live() -> None:
    """The pump's coefficient is fitted on B's recycle draw and the LT-11 dead time on its instrument."""
    paths = [coordinate.path for coordinate in build().parameter_vector().coordinates]

    assert paths == [".nodes['B'].draw_law_params['recycle'].coefficient", ".instruments['LT11'].delay_h"]
