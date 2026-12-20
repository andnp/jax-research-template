"""One-call acceptance runner: supply a build and its gate inputs once, get every gate's verdict (ADR 008).

    config = AcceptanceConfig(
        build=build, params=params, initial=initial, actions=actions, exogenous=exogenous, key=key,
        boundary=BoundaryInput(rows=recorded, tolerance=1e-4),
        heldout=HeldoutInput(rows=held_out, thresholds={"lt_a": SensorThreshold("m", rmse=0.002, peak=0.005)}),
        batched=BatchedInput(lanes=2, changed_lane=1, change_index=0, command="inflow_a", delta=1.0, first_affected=1),
        closure=ClosureInput(scopes={"tank_a.water": ("a.inflow", "a.outflow", "a.spill")}, thresholds={"water": 1e-4}),
        spill=SpillInput(
            initial=crossing,
            actions={name: jnp.expand_dims(value, 0) for name, value in action.items()},
            exogenous=jax.tree.map(lambda value: jnp.expand_dims(value, 0), step_exogenous),
            inventory="tank_a.water",
            transfer_keys=("a.inflow", "a.outflow", "a.spill"),
            spill_key="a.spill",
            interval_range=(0, 1),
            threshold=0.002,
            expected_spills=(0.3,),
        ),
        delay=DelayInput(delayed=slower_lag, sensor_paths=("sensor.lag_a",), measurement_sensors=("lt_a",)),
        accounting=AccountingInput(always_changing=("lt_a", "lt_b")),
        faults=FaultInput(mutations=(FaultMutation("swapped sensors", swap_build),)),
    )
    report = run_acceptance(config)
    print(report.to_markdown())

A gate whose input is None reports UNAVAILABLE with "not configured: set AcceptanceConfig.<field> (<InputType>)". Acceptance requires every gate to PASS.
No published source: implements ADR 008.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import jax

from process_control.acceptance import accounting, batched, boundary, closure, delay, faults, heldout, spill
from process_control.acceptance.adapter import Build, ParameterVector
from process_control.acceptance.faults import FaultInput
from process_control.acceptance.heldout import SensorThreshold, StateThreshold
from process_control.acceptance.report import GateResult, Verdict, unavailable
from process_control.unit_registry import unit_definition

_GATE_BY_ID = {
    "G1": boundary.GATE,
    "G2": heldout.GATE,
    "G3": batched.GATE,
    "G4": closure.GATE,
    "G5": spill.GATE,
    "G6": delay.GATE,
    "G7": faults.GATE,
    "G8": accounting.GATE,
}


@dataclass(frozen=True, slots=True)
class BoundaryInput:
    """Recorded rows for G1 (N+1 boundaries per sensor) and the alignment tolerance."""

    rows: Mapping[str, jax.Array]
    tolerance: float


@dataclass(frozen=True, slots=True)
class HeldoutInput:
    """Held-out sensor and state rows with their independent error limits."""

    rows: Mapping[str, jax.Array]
    thresholds: Mapping[str, SensorThreshold]
    state_rows: Mapping[tuple[str, ...], jax.Array] = field(default_factory=dict)
    state_thresholds: Mapping[tuple[str, ...], StateThreshold] = field(default_factory=dict)
    state_units: Mapping[tuple[str, ...], str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.state_thresholds) != set(self.state_units):
            raise ValueError("G2 state units must name every state threshold exactly once")


@dataclass(frozen=True, slots=True)
class BatchedInput:
    """G3 lane setup: the perturbed command, its lane, interval and size, and the first boundary it must reach."""

    lanes: int
    changed_lane: int
    change_index: int
    command: str
    delta: float
    first_affected: int


@dataclass(frozen=True, slots=True)
class ClosureInput:
    """G4 inventory scopes with their transfer keys, and thresholds keyed by basis."""

    scopes: Mapping[str, Sequence[str]]
    thresholds: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class SpillInput[ExogenousT]:
    """G5 schedule and half-open interval range with a per-interval or cumulative oracle."""

    initial: Mapping[str, jax.Array]
    actions: Mapping[str, jax.Array]
    exogenous: ExogenousT
    inventory: str
    transfer_keys: Sequence[str]
    spill_key: str
    interval_range: tuple[int, int]
    threshold: float
    expected_spills: Sequence[float] | None = None
    expected_total_spill: float | None = None

    def __post_init__(self) -> None:
        start, stop = self.interval_range
        if start < 0 or stop <= start:
            raise ValueError("G5 interval range must be a non-empty half-open range")
        if (self.expected_spills is None) == (self.expected_total_spill is None):
            raise ValueError("G5 requires exactly one per-interval or cumulative spill oracle")
        if self.expected_spills is not None and len(self.expected_spills) != stop - start:
            raise ValueError("G5 per-interval oracle length must match the interval range")
        if self.spill_key not in self.transfer_keys:
            raise ValueError("G5 transfer keys must include the spill key")
        if self.threshold <= 0:
            raise ValueError("G5 threshold must be positive")


@dataclass(frozen=True, slots=True)
class DelayInput:
    """G6: a vector that differs from the base only in sensor-dynamics coordinates, and the sensors that must move."""

    delayed: ParameterVector
    sensor_paths: Sequence[str]
    measurement_sensors: Sequence[str]


@dataclass(frozen=True, slots=True)
class AccountingInput:
    """G8 sensor motion limits and half-open intervals where plateaus are allowed."""

    always_changing: Sequence[str]
    motion_tolerances: Mapping[str, float]
    plateau_intervals: Mapping[str, Sequence[tuple[int, int]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.always_changing:
            raise ValueError("G8 requires at least one always-changing sensor")
        if set(self.motion_tolerances) != set(self.always_changing):
            raise ValueError("G8 motion tolerances must name every always-changing sensor exactly once")
        if set(self.plateau_intervals) - set(self.always_changing):
            raise ValueError("G8 plateau intervals must name only always-changing sensors")
        if any(tolerance <= 0 for tolerance in self.motion_tolerances.values()):
            raise ValueError("G8 motion tolerances must be positive")
        for sensor, intervals in self.plateau_intervals.items():
            previous_end = 0
            for start, end in intervals:
                if start < previous_end or start < 0 or end <= start:
                    raise ValueError(f"G8 plateau intervals for {sensor} must be ordered non-empty [a, b) ranges")
                previous_end = end


@dataclass(frozen=True, slots=True)
class AcceptanceConfig[ExogenousT]:
    """Everything an author supplies once. Each optional input enables its gate; None leaves the gate UNAVAILABLE."""

    build: Build[ExogenousT]
    params: ParameterVector
    initial: Mapping[str, jax.Array]
    actions: Mapping[str, jax.Array]
    exogenous: ExogenousT
    key: jax.Array
    boundary: BoundaryInput | None = None
    heldout: HeldoutInput | None = None
    batched: BatchedInput | None = None
    closure: ClosureInput | None = None
    spill: SpillInput[ExogenousT] | None = None
    delay: DelayInput | None = None
    accounting: AccountingInput | None = None
    faults: FaultInput[ExogenousT] | None = None
    not_applicable: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate explicit gate exclusions against the configured gate inputs."""
        configured = {
            "G1": self.boundary is not None,
            "G2": self.heldout is not None,
            "G3": self.batched is not None,
            "G4": self.closure is not None,
            "G5": self.spill is not None,
            "G6": self.delay is not None,
            "G7": self.faults is not None,
            "G8": self.accounting is not None,
        }
        for gate_id, reason in self.not_applicable.items():
            if gate_id not in _GATE_BY_ID:
                raise ValueError(f"unknown acceptance gate: {gate_id}")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{gate_id} not_applicable reason must be non-empty")
            if configured[gate_id]:
                raise ValueError(f"{gate_id} cannot be configured and not applicable")
        if self.heldout is not None:
            for sensor, threshold in self.heldout.thresholds.items():
                native_unit = self.build.sensor_units.get(sensor)
                if native_unit is not None and unit_definition(native_unit).dimension != unit_definition(threshold.unit).dimension:
                    raise ValueError(f"G2 oracle unit {threshold.unit!r} has the wrong dimension for sensor {sensor!r}")
            for path, threshold in self.heldout.state_thresholds.items():
                native_unit = self.heldout.state_units[path]
                if unit_definition(native_unit).dimension != unit_definition(threshold.unit).dimension:
                    raise ValueError(f"G2 oracle unit {threshold.unit!r} has the wrong dimension for state path {path!r}")


@dataclass(frozen=True, slots=True)
class AcceptanceReport:
    """Gate results in G1..G8 order with the overall verdict and a markdown rendering."""

    results: tuple[GateResult, ...]

    @property
    def verdict(self) -> Verdict:
        """FAIL wins; unavailable blocks PASS; NOT_APPLICABLE counts as satisfied."""
        verdicts = {result.verdict for result in self.results}
        if Verdict.FAIL in verdicts:
            return Verdict.FAIL
        if Verdict.UNAVAILABLE in verdicts:
            return Verdict.UNAVAILABLE
        return Verdict.PASS

    def to_markdown(self) -> str:
        """Overall verdict and one table row per gate, ready to paste into a report."""
        lines = [
            f"Overall: **{self.verdict.value}**",
            "",
            "| Gate | Verdict | Worst case | Threshold | Intervals | Reason |",
            "|---|---|---|---|---|---|",
        ]
        for result in self.results:
            intervals = (
                f"{result.evaluated} evaluated, {result.held} held, {result.invalid} invalid, {result.failed} failed"
            )
            reason = result.reason.replace("|", "\\|")
            lines.append(
                f"| {result.gate} | {result.verdict.value} | {_number(result.worst_case)} | "
                f"{_number(result.threshold)} | {intervals} | {reason} |"
            )
        return "\n".join(lines)


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.3g}"


def _not_configured(gate: str, field: str, input_type: type) -> GateResult:
    return unavailable(gate, f"not configured: set AcceptanceConfig.{field} ({input_type.__name__})")


def _not_applicable[ExogenousT](config: AcceptanceConfig[ExogenousT], gate_id: str) -> GateResult | None:
    reason = config.not_applicable.get(gate_id)
    if reason is None:
        return None
    return GateResult(_GATE_BY_ID[gate_id], Verdict.NOT_APPLICABLE, reason, 0, 0, 0, 0, None, None)


def _boundary[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.boundary is None:
        return _not_configured(boundary.GATE, "boundary", BoundaryInput)
    return boundary.boundary_alignment(
        config.build,
        config.params,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        rows=config.boundary.rows,
        key=config.key,
        tolerance=config.boundary.tolerance,
    )


def _heldout[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.heldout is None:
        return _not_configured(heldout.GATE, "heldout", HeldoutInput)
    return heldout.heldout_error(
        config.build,
        config.params,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        rows=config.heldout.rows,
        thresholds=config.heldout.thresholds,
        state_rows=config.heldout.state_rows,
        state_thresholds=config.heldout.state_thresholds,
        state_units=config.heldout.state_units,
        key=config.key,
    )


def _batched[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.batched is None:
        return _not_configured(batched.GATE, "batched", BatchedInput)
    lane = config.batched
    return batched.batched_transition(
        config.build,
        config.params,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        key=config.key,
        lanes=lane.lanes,
        changed_lane=lane.changed_lane,
        change_index=lane.change_index,
        command=lane.command,
        delta=lane.delta,
        first_affected=lane.first_affected,
    )


def _closure[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.closure is None:
        return _not_configured(closure.GATE, "closure", ClosureInput)
    return closure.inventory_closure(
        config.build,
        config.params,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        key=config.key,
        scopes=config.closure.scopes,
        thresholds=config.closure.thresholds,
    )


def _spill[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.spill is None:
        return _not_configured(spill.GATE, "spill", SpillInput)
    crossing = config.spill
    return spill.spill_across_crossing(
        config.build,
        config.params,
        initial=crossing.initial,
        actions=crossing.actions,
        exogenous=crossing.exogenous,
        key=config.key,
        inventory=crossing.inventory,
        transfer_keys=crossing.transfer_keys,
        spill_key=crossing.spill_key,
        interval_range=crossing.interval_range,
        expected_spills=crossing.expected_spills,
        expected_total_spill=crossing.expected_total_spill,
        threshold=crossing.threshold,
    )


def _delay[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.delay is None:
        return _not_configured(delay.GATE, "delay", DelayInput)
    return delay.delay_isolation(
        config.build,
        config.params,
        delayed=config.delay.delayed,
        sensor_paths=config.delay.sensor_paths,
        measurement_sensors=config.delay.measurement_sensors,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        key=config.key,
    )


def _accounting[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> GateResult:
    if config.accounting is None:
        return _not_configured(accounting.GATE, "accounting", AccountingInput)
    return accounting.interval_accounting(
        config.build,
        config.params,
        initial=config.initial,
        actions=config.actions,
        exogenous=config.exogenous,
        key=config.key,
        always_changing=config.accounting.always_changing,
        motion_tolerances=config.accounting.motion_tolerances,
        plateau_intervals=config.accounting.plateau_intervals,
    )


def _faults[ExogenousT](config: AcceptanceConfig[ExogenousT], reference: tuple[GateResult, ...]) -> GateResult:
    if config.faults is None:
        return _not_configured(faults.GATE, "faults", FaultInput)
    outcomes = {
        mutation.name: run_acceptance(
            replace(config, build=mutation.transform(config.build), faults=None)
        ).results
        for mutation in config.faults.mutations
    }
    return faults.fault_injection(config.faults.mutations, reference=reference, outcomes=outcomes)


def run_acceptance[ExogenousT](config: AcceptanceConfig[ExogenousT]) -> AcceptanceReport:
    """Run every gate whose input is configured; G7 checks its faults against the other gates' results on this build."""
    measured = (
        _not_applicable(config, "G1") or _boundary(config),
        _not_applicable(config, "G2") or _heldout(config),
        _not_applicable(config, "G3") or _batched(config),
        _not_applicable(config, "G4") or _closure(config),
        _not_applicable(config, "G5") or _spill(config),
        _not_applicable(config, "G6") or _delay(config),
    )
    accounting_result = _not_applicable(config, "G8") or _accounting(config)
    fault_result = _not_applicable(config, "G7") or _faults(config, (*measured, accounting_result))
    return AcceptanceReport((*measured, fault_result, accounting_result))
