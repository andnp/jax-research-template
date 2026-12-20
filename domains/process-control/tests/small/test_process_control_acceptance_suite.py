"""One-call acceptance runner on a two-tank build: a configured build passes, missing inputs and faults block it."""

import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from process_control.acceptance import (
    AcceptanceConfig,
    AcceptanceReport,
    AccountingInput,
    BatchedInput,
    BoundaryInput,
    Build,
    ClosureInput,
    Coordinate,
    DelayInput,
    FaultInput,
    FaultMutation,
    GateResult,
    HeldoutInput,
    ParameterVector,
    SensorThreshold,
    SpillInput,
    Step,
    Verdict,
    accounting,
    batched,
    boundary,
    closure,
    delay,
    drop_spill,
    faults,
    heldout,
    run_acceptance,
    sensor_gain,
    sensor_offset,
    sensor_to_action,
    shift_sensor_boundary,
    spill,
    transfer_sign,
)
from process_control.acceptance.heldout import StateThreshold

AREA_A = 2.0
AREA_B = 1.5
CAP_VOLUME = 0.4
DT = 2.0
SUBSTEPS = 20
HORIZON = 10
LEVEL_0 = 0.1
CROSSING_LEVEL_A = 0.195
INFLOW_A = 72.0
INFLOW_B = 20.0
AMBIENT_B = 10.0
OUTLET = 36.0
LAG_HOURS = 0.02
SCOPES = {"tank_a.water": ("a.inflow", "a.outflow", "a.spill")}

GATES = (
    boundary.GATE,
    heldout.GATE,
    batched.GATE,
    closure.GATE,
    spill.GATE,
    delay.GATE,
    faults.GATE,
    accounting.GATE,
)
GATE_BY_FIELD = {
    "boundary": boundary.GATE,
    "heldout": heldout.GATE,
    "batched": batched.GATE,
    "closure": closure.GATE,
    "spill": spill.GATE,
    "delay": delay.GATE,
    "faults": faults.GATE,
    "accounting": accounting.GATE,
}
OPTIONAL_FIELDS = tuple(GATE_BY_FIELD)
INPUT_BY_FIELD = {
    "boundary": BoundaryInput,
    "heldout": HeldoutInput,
    "batched": BatchedInput,
    "closure": ClosureInput,
    "spill": SpillInput,
    "delay": DelayInput,
    "faults": FaultInput,
    "accounting": AccountingInput,
}


class TwoTanks:
    """Tank A with an overflow cap and a lagged level sensor, tank B filling from inflow and ambient.

    The fixture's own physics is the reference; each knob injects one fault.
    """

    sensor_units: Mapping[str, str] = {"lt_a": "m", "lt_b": "m"}
    transfer_units: Mapping[str, str] = {
        "a.inflow": "m3",
        "a.outflow": "m3",
        "a.spill": "m3",
        "b.inflow": "m3",
        "b.outflow": "m3",
        "b.ambient": "m3",
    }

    def __init__(self, *, book_spill: bool = True, swap_sensors: bool = False) -> None:
        self.book_spill = book_spill
        self.swap_sensors = swap_sensors

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> tuple[jax.Array, ...]:
        level_a = initial["level_a"]
        return (AREA_A * level_a, AREA_B * initial["level_b"], level_a)

    def sensors(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        _, volume_b, lagged_a = state
        readings = {"lt_a": lagged_a, "lt_b": volume_b / AREA_B}
        if self.swap_sensors:
            return {"lt_a": readings["lt_b"], "lt_b": readings["lt_a"]}
        return readings

    def inventories(self, state: tuple[jax.Array, ...]) -> dict[str, jax.Array]:
        return {"tank_a.water": state[0]}

    def compile(self, params: jax.Array) -> Callable[..., Step]:
        outlet_a = params[0] / 3600.0
        outlet_b = params[1] / 3600.0
        tau = params[2] * 3600.0
        sub_dt = DT / SUBSTEPS
        book_spill = self.book_spill

        def transition(
            state: tuple[jax.Array, ...],
            action: Mapping[str, jax.Array],
            exogenous: Mapping[str, jax.Array],
            key: jax.Array,
        ) -> Step:
            del key
            qa = action["inflow_a"] / 3600.0
            qb = action["inflow_b"] / 3600.0
            ambient = exogenous["ambient_b"] / 3600.0
            zero = jnp.zeros(())

            def substep(carry: tuple, _: None) -> tuple[tuple, None]:
                va, vb, lag, booked = carry
                out_a = outlet_a * jnp.sqrt(jnp.maximum(va / AREA_A, 0.0))
                out_b = outlet_b * jnp.sqrt(jnp.maximum(vb / AREA_B, 0.0))
                pre = va + sub_dt * (qa - out_a)
                spill_now = jnp.maximum(pre - CAP_VOLUME, 0.0)
                flows = (sub_dt * qa, sub_dt * out_a, spill_now, sub_dt * qb, sub_dt * out_b, sub_dt * ambient)
                va_new = pre - spill_now
                vb_new = vb + sub_dt * (qb + ambient - out_b)
                lag_new = lag + sub_dt * (va_new / AREA_A - lag) / tau
                return (va_new, vb_new, lag_new, tuple(x + y for x, y in zip(booked, flows, strict=True))), None

            zeros = (zero,) * 6
            (va, vb, lag, (in_a, out_a, spill_sum, in_b, out_b, amb_sum)), _ = jax.lax.scan(
                substep, (*state, zeros), None, length=SUBSTEPS
            )
            state_out = (va, vb, lag)
            booked_spill = spill_sum if book_spill else zero
            sensors = self.sensors(state_out)
            transfers = {
                "a.inflow": in_a,
                "a.outflow": -out_a,
                "a.spill": -booked_spill,
                "b.inflow": in_b,
                "b.outflow": -out_b,
                "b.ambient": amb_sum,
            }
            status = {
                "held": jnp.array(False),
                "sensors_valid": jnp.all(jnp.isfinite(jnp.stack([sensors["lt_a"], sensors["lt_b"]]))),
                "exogenous_valid": jnp.isfinite(exogenous["ambient_b"]),
                "plant_valid": jnp.all(jnp.isfinite(jnp.stack(state_out))),
            }
            return Step(state=state_out, sensors=sensors, transfers=transfers, status=status)

        return transition


def _oracle(level_a0: float, level_b0: float, inflow_a: float, inflow_b: float, ambient: float, steps: int) -> tuple[list[float], list[float], list[float]]:
    """Plain-float replay of the same substep scheme: lagged level A, level B, and spill per interval."""
    va, vb, lag = AREA_A * level_a0, AREA_B * level_b0, level_a0
    lagged, level_b, spills = [lag], [level_b0], []
    tau = LAG_HOURS * 3600.0
    sub_dt = DT / SUBSTEPS
    for _ in range(steps):
        spill_total = 0.0
        for _ in range(SUBSTEPS):
            out_a = OUTLET / 3600.0 * math.sqrt(max(va / AREA_A, 0.0))
            out_b = OUTLET / 3600.0 * math.sqrt(max(vb / AREA_B, 0.0))
            pre = va + sub_dt * (inflow_a / 3600.0 - out_a)
            spill_now = max(pre - CAP_VOLUME, 0.0)
            va, vb = pre - spill_now, vb + sub_dt * ((inflow_b + ambient) / 3600.0 - out_b)
            lag = lag + sub_dt * (va / AREA_A - lag) / tau
            spill_total += spill_now
        lagged.append(lag)
        level_b.append(vb / AREA_B)
        spills.append(spill_total)
    return lagged, level_b, spills


def _params(*, lag_hours: float = LAG_HOURS) -> ParameterVector:
    coordinates = (
        Coordinate("tank.a.outlet", OUTLET, "m3/h", 0.0, 3600.0, "test fixture"),
        Coordinate("tank.b.outlet", OUTLET, "m3/h", 0.0, 3600.0, "test fixture"),
        Coordinate("sensor.lag_a", lag_hours, "h", 0.0, 1.0, "test fixture"),
    )
    return ParameterVector(jnp.asarray([coordinate.value for coordinate in coordinates]), coordinates)


_LAGGED, _LEVEL_B, _ = _oracle(LEVEL_0, LEVEL_0, INFLOW_A, INFLOW_B, AMBIENT_B, HORIZON)
_ROWS = {"lt_a": jnp.asarray(_LAGGED), "lt_b": jnp.asarray(_LEVEL_B)}
_CROSSING_SPILL = _oracle(CROSSING_LEVEL_A, LEVEL_0, INFLOW_A, INFLOW_B, AMBIENT_B, 1)[2][0]


def _config(
    build: TwoTanks, faults_input: FaultInput[Mapping[str, jax.Array]] | None = None
) -> AcceptanceConfig[Mapping[str, jax.Array]]:
    return AcceptanceConfig(
        build=build,
        params=_params(),
        initial={"level_a": jnp.asarray(LEVEL_0), "level_b": jnp.asarray(LEVEL_0)},
        actions={"inflow_a": jnp.full((HORIZON,), INFLOW_A), "inflow_b": jnp.full((HORIZON,), INFLOW_B)},
        exogenous={"ambient_b": jnp.full((HORIZON,), AMBIENT_B)},
        key=jax.random.key(0),
        boundary=BoundaryInput(rows=_ROWS, tolerance=1e-4),
        heldout=HeldoutInput(
            rows=_ROWS,
            thresholds={
                "lt_a": SensorThreshold("m", rmse=0.002, peak=0.005),
                "lt_b": SensorThreshold("m", rmse=0.002, peak=0.005),
            },
            state_rows={("1",): jnp.asarray(_LEVEL_B) * AREA_B},
            state_thresholds={("1",): StateThreshold(unit="m3", rmse=0.002, peak=0.005)},
            state_units={("1",): "m3"},
        ),
        batched=BatchedInput(lanes=2, changed_lane=1, change_index=0, command="inflow_a", delta=1.0, first_affected=1),
        closure=ClosureInput(scopes=SCOPES, thresholds={"water": 1e-4}),
        spill=SpillInput(
            initial={"level_a": jnp.asarray(CROSSING_LEVEL_A), "level_b": jnp.asarray(LEVEL_0)},
            actions={"inflow_a": jnp.asarray([INFLOW_A]), "inflow_b": jnp.asarray([INFLOW_B])},
            exogenous={"ambient_b": jnp.asarray([AMBIENT_B])},
            inventory="tank_a.water",
            transfer_keys=SCOPES["tank_a.water"],
            spill_key="a.spill",
            interval_range=(0, 1),
            threshold=0.002,
            expected_spills=(_CROSSING_SPILL,),
        ),
        delay=DelayInput(
            delayed=_params(lag_hours=2 * LAG_HOURS),
            sensor_paths=["sensor.lag_a"],
            measurement_sensors=["lt_a"],
        ),
        accounting=AccountingInput(
            always_changing=["lt_a", "lt_b"], motion_tolerances={"lt_a": 1e-12, "lt_b": 1e-12}
        ),
        faults=faults_input,
    )


def _with_swap_fault() -> FaultInput[Mapping[str, jax.Array]]:
    def swap_build(_build: Build[Mapping[str, jax.Array]]) -> Build[Mapping[str, jax.Array]]:
        return TwoTanks(swap_sensors=True)

    return FaultInput[Mapping[str, jax.Array]](
        mutations=(
            FaultMutation("level sensors swapped", swap_build),
        )
    )


@pytest.fixture(scope="module")
def configured_report() -> AcceptanceReport:
    """All eight gates configured on the reference build, with one swapped-sensor fault."""
    return run_acceptance(_config(TwoTanks(), _with_swap_fault()))


def _result(report: AcceptanceReport, gate: str) -> GateResult:
    return next(result for result in report.results if result.gate == gate)


def test_fully_configured_reference_build_passes_every_gate(configured_report: AcceptanceReport) -> None:
    """With every input supplied, the reference build passes all eight gates in order."""
    assert [result.gate for result in configured_report.results] == list(GATES)
    assert [result.verdict for result in configured_report.results] == [Verdict.PASS] * len(GATES)
    assert configured_report.verdict is Verdict.PASS


def test_standard_fault_mutations_use_the_build_transform_path() -> None:
    """All standard mutations are Build transforms and each is caught by the configured gates."""
    mutations = (
        sensor_gain(TwoTanks(), "lt_a", 2.0),
        sensor_offset(TwoTanks(), "lt_a", 0.1),
        transfer_sign(TwoTanks(), "a.outflow"),
        drop_spill(TwoTanks(), "a.spill"),
        sensor_to_action(TwoTanks(), "lt_a", "inflow_a"),
        shift_sensor_boundary(TwoTanks(), "lt_a"),
    )
    config = replace(_config(TwoTanks()), faults=FaultInput(mutations=mutations))

    report = run_acceptance(config)
    g7 = _result(report, faults.GATE)

    assert g7.verdict is Verdict.PASS, report.to_markdown()
    assert g7.evaluated == len(mutations)


def test_sensor_feedback_mutation_requires_matching_action_shape() -> None:
    """A sensor cannot replace an action with an incompatible pytree leaf shape."""
    reference = TwoTanks()
    build = sensor_to_action(reference, "lt_a", "inflow_a").transform(reference)
    params = _params()
    initial = {"level_a": jnp.asarray(LEVEL_0), "level_b": jnp.asarray(LEVEL_0)}
    state = build.initial_state(params.values, initial)
    transition = build.compile(params.values)

    with pytest.raises(ValueError, match="must have the same shape"):
        transition(
            state,
            {"inflow_a": jnp.asarray([INFLOW_A])},
            {"ambient_b": jnp.asarray(AMBIENT_B)},
            jax.random.key(0),
        )


@pytest.mark.parametrize("field", OPTIONAL_FIELDS)
def test_omitting_a_gate_input_leaves_that_gate_unavailable_and_blocks_acceptance(field: str) -> None:
    """A gate without its input is UNAVAILABLE, names the config attribute and input type, and blocks acceptance."""
    changes: dict[str, Any] = {field: None}
    config = replace(_config(TwoTanks(), _with_swap_fault()), **changes)

    report = run_acceptance(config)

    result = _result(report, GATE_BY_FIELD[field])
    assert result.verdict is Verdict.UNAVAILABLE
    assert result.reason == f"not configured: set AcceptanceConfig.{field} ({INPUT_BY_FIELD[field].__name__})"
    assert report.verdict is not Verdict.PASS


def test_accounting_requires_at_least_one_always_changing_sensor() -> None:
    """An empty G8 sensor declaration is a configuration error."""
    with pytest.raises(ValueError, match="G8 requires at least one always-changing sensor"):
        AccountingInput(always_changing=(), motion_tolerances={})


def test_accounting_requires_positive_motion_tolerances() -> None:
    """A zero motion threshold would disable the G8 motion check."""
    with pytest.raises(ValueError, match="G8 motion tolerances must be positive"):
        AccountingInput(always_changing=("lt_a",), motion_tolerances={"lt_a": 0.0})


def test_accounting_requires_tolerance_for_every_sensor() -> None:
    """Every always-changing sensor has its own explicit motion tolerance."""
    with pytest.raises(ValueError, match="name every always-changing sensor exactly once"):
        AccountingInput(always_changing=("lt_a",), motion_tolerances={})


def test_config_rejects_sensor_oracle_unit_with_wrong_dimension() -> None:
    """A sensor oracle unit must have the same registry dimension as the declared sensor."""
    config = _config(TwoTanks())
    assert config.heldout is not None
    heldout = replace(
        config.heldout,
        thresholds={"lt_a": SensorThreshold("kg", rmse=2.0, peak=5.0)},
    )

    with pytest.raises(ValueError, match="wrong dimension for sensor 'lt_a'"):
        replace(config, heldout=heldout)


def test_config_rejects_state_oracle_unit_with_wrong_dimension() -> None:
    """A state oracle unit must have the same registry dimension as the declared state target."""
    config = _config(TwoTanks())
    assert config.heldout is not None
    path = ("1",)
    heldout = replace(
        config.heldout,
        state_thresholds={path: StateThreshold(unit="kg", rmse=2.0, peak=5.0)},
    )

    with pytest.raises(ValueError, match="wrong dimension for state path"):
        replace(config, heldout=heldout)


def test_declared_not_applicable_gate_reports_reason_and_allows_acceptance() -> None:
    """A gate omitted with an explicit reason is satisfied and includes that reason in the report."""
    config = replace(
        _config(TwoTanks(), _with_swap_fault()),
        spill=None,
        not_applicable={"G5": "plant has no overflow outlet"},
    )

    report = run_acceptance(config)
    result = _result(report, spill.GATE)

    assert result.verdict is Verdict.NOT_APPLICABLE
    assert result.reason == "plant has no overflow outlet"
    assert report.verdict is Verdict.PASS
    assert "| G5 mid-interval spill | not_applicable |" in report.to_markdown()
    assert "plant has no overflow outlet" in report.to_markdown()


@pytest.mark.parametrize("reason", ["", "   "])
def test_not_applicable_requires_a_non_empty_reason(reason: str) -> None:
    """Blank exclusion reasons fail config validation."""
    with pytest.raises(ValueError, match="G5 not_applicable reason must be non-empty"):
        replace(_config(TwoTanks()), spill=None, not_applicable={"G5": reason})


def test_configured_gate_cannot_be_declared_not_applicable() -> None:
    """A gate cannot have both an evaluator input and a NOT_APPLICABLE declaration."""
    with pytest.raises(ValueError, match="G5 cannot be configured and not applicable"):
        replace(_config(TwoTanks()), not_applicable={"G5": "no overflow outlet"})


def test_unknown_not_applicable_gate_is_rejected() -> None:
    """Only the suite's named gates can be declared not applicable."""
    with pytest.raises(ValueError, match="unknown acceptance gate: G9"):
        replace(_config(TwoTanks()), not_applicable={"G9": "not a suite gate"})


def test_faulty_build_fails_and_names_the_gates_that_catch_it() -> None:
    """A build that never books spill fails the closure and spill gates, and the report names both."""
    report = run_acceptance(_config(TwoTanks(book_spill=False)))

    failing = [result.gate for result in report.results if result.verdict is Verdict.FAIL]
    assert failing == [closure.GATE, spill.GATE]
    assert report.verdict is Verdict.FAIL


def test_markdown_has_one_row_per_gate_with_its_verdict(configured_report: AcceptanceReport) -> None:
    """The markdown table lists every gate with its verdict, and states the overall verdict."""
    markdown = configured_report.to_markdown()

    assert markdown.startswith("Overall: **pass**")
    for gate in GATES:
        assert f"| {gate} | pass |" in markdown


def _gate(gate: str, verdict: Verdict, reason: str = "") -> GateResult:
    return GateResult(gate, verdict, reason, 1, 0, 0, 0, None, None)


def test_fail_outranks_unavailable_and_both_block_acceptance() -> None:
    """Overall FAIL wins over UNAVAILABLE; any non-PASS gate keeps the report from passing."""
    unavailable_only = AcceptanceReport((_gate("a", Verdict.PASS), _gate("b", Verdict.UNAVAILABLE)))
    failing = AcceptanceReport((_gate("a", Verdict.UNAVAILABLE), _gate("b", Verdict.FAIL)))

    assert unavailable_only.verdict is Verdict.UNAVAILABLE
    assert failing.verdict is Verdict.FAIL


def test_markdown_escapes_pipes_in_reasons() -> None:
    """A pipe inside a reason must not split the table row."""
    report = AcceptanceReport((_gate("a", Verdict.FAIL, "left | right"),))

    assert "| a | fail | - | - | 1 evaluated, 0 held, 0 invalid, 0 failed | left \\| right |" in report.to_markdown()
