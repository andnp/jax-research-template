# ADR 008: Build-agnostic acceptance adapter and gates

## Status

Accepted (2026-12-20).

## Context

The blind trials ([roadmap](../roadmap.md), evidence for T-101 and R-2) gave SDK-assisted authors and standalone JAX authors the same packet, but not the same gates. Each trial had its own evaluator: `projects/process-control-baselines/results/tank-authoring-32692e50/evaluator/score.py` checks only level RMSE and peak error, and excludes the initial boundary; `projects/process-control-baselines/results/recycle-blind-32692e50/evaluator/check.py` runs a vmapped rollout and checks levels, spill, tracer and a delay-isolation gate. Neither checks held or invalid counts beyond a single `failed` flag, and neither checks tracer closure through an integrated ledger. The SDK reviews found that the SDK accepted wrong wiring silently and that its transitions were not expressible for the trial plants ([roadmap, SDK review](../roadmap.md#evidence-from-the-sdk-review-2026-12-17)).

[SPEC.md](../../SPEC.md#proposed-authoring-and-validation-contract) requires every check to publish pass, fail or unavailable with reason, support, threshold and worst case, and requires a required unavailable check to block qualification. [coverage.md](../coverage.md#recommended-shared-work) asks for one executable check per family, with negative controls for each balance.

This ADR defines one acceptance suite that scores any build through the same small adapter. A build is an SDK model wrapped by a thin adapter, or a standalone JAX module implementing the adapter directly. Both arms of a blind trial face identical gates.

## Decision

### 1. Adapter protocol

A build exposes an initial state, one compiled transition and a named parameter vector. Oracles never import the build.

```python
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import jax

PyTree = Any


@dataclass(frozen=True)
class Coordinate:
    path: str          # dotted, unique, e.g. "T101.outlet.cd"
    value: float       # frozen fit or datasheet value
    unit: str          # label validated by process_control/unit_registry.py
    low: float
    high: float
    source: str        # datasheet, fit report or citation; required


class ParameterVector(Protocol):
    coordinates: tuple[Coordinate, ...]   # the order of the flat jax.Array
    def digest(self) -> str: ...          # SHA-256 over paths, units and values


@dataclass(frozen=True)
class Step:
    state: PyTree                          # opaque to the suite; must be a JAX pytree
    sensors: Mapping[str, jax.Array]       # one reading per sensor at the boundary
    transfers: Mapping[str, jax.Array]     # signed interval integrals, positive in, keyed "owner.basis"
    status: Mapping[str, jax.Array]        # integration_status, held, sensors_valid, exogenous_valid, plant_valid


class Build(Protocol):
    sensor_units: Mapping[str, str]        # label per sensor, checked against the oracle's units
    transfer_units: Mapping[str, str]      # e.g. {"T101.water": "m3", "T101.tracer": "kg"}

    def initial_state(self, params: jax.Array, initial: Mapping[str, jax.Array]) -> PyTree: ...

    def compile(self, params: jax.Array) -> Callable[
        [PyTree, Mapping[str, jax.Array], Mapping[str, jax.Array], jax.Array], Step
    ]:
        """Return transition(state, action, exogenous, key) -> Step, safe under jax.jit and jax.vmap."""

    def inventories(self, state: PyTree) -> Mapping[str, jax.Array]:
        """Inventory per declared scope and basis, e.g. "T101.water" in m3, "plant.tracer" in kg."""

    def sensors(self, state: PyTree) -> Mapping[str, jax.Array]:
        """Read every declared sensor at a boundary without advancing."""
```

Rules the suite enforces on the protocol:

- `params` is a flat array in `ParameterVector.coordinates` order. The suite refuses to re-fit; it records the digest and fails if the build reports different coordinates.
- `transfers` are integrated over the interval (accepted quadratures, never endpoint rate times `dt`). Any build that cannot produce them reports the closure gate as unavailable, not pass.
- `status` must report held, invalid and failed intervals explicitly. The suite also recomputes held counts from the raw readings and fails G8 when a repeated reading is not flagged held.
- `initial` covers every state variable the transition needs. No hidden defaults read from recorded data.
- Boundary 0 sensor readings come from `Build.sensors(initial_state)`; the caller never supplies them (amended 2026-12-18).

**SDK wrapper.** `BoundModel` ([model.py](../../src/process_control/model.py), `init` at line 209, `step` at line 273) satisfies the protocol through a thin class, roughly 30 lines:

```python
class BoundModelBuild:
    def __init__(self, model: BoundModel, decode: Callable[[jax.Array], Params]) -> None: ...
    def compile(self, params: jax.Array):
        sdk_params = self.decode(params)            # ParameterSpace path mapping, sysid/parameter_space.py
        def transition(handle, action, exogenous, key):
            handle, sensors, status = self.model.step(handle, action, exogenous, key, sdk_params)
            return Step(handle, sensors, transfers=..., status=...)   # see Consequences: gap
        return transition
```

Gaps the wrapper cannot close today: `BoundModel.init` takes no explicit initial state (initial plant state comes from params and the flowsheet); `step` returns no integrated transfers (ledgers are opt-in, see [transfers.py](../../src/process_control/conservation/transfers.py)); `inspect()` reports `plant.*` with unit `None` (model.py line 491). `StepStatus` already carries `action_clipped` (model.py line 152), so M5d item 5 may be partly done; verify before relying on it.

A standalone build implements `Build` directly in pure JAX. It imports nothing from the SDK.

### 2. Gates

Every gate reports `pass`, `fail` or `unavailable`, plus counts of evaluated, held, invalid and failed intervals, the threshold and the worst case. A missing adapter element, missing oracle data or fewer valid intervals than the gate's declared minimum makes the gate `unavailable`. Any held, invalid or failed interval in a gate that requires full validity makes it `fail`. Intervals are never dropped silently.

Thresholds are inherited from the trials as proposals (level RMSE 2 mm, peak 5 mm, volume and spill 0.002 m³, tracer 0.01 kg, water 1e-4 m³, delay isolation 1e-5). They are not re-derived here.

**G1 N+1 boundary alignment.** Checks that the build returns one state and one sensor set per boundary, N+1 boundaries for N intervals, and that point prediction i aligns with recorded row i+1 (N+1 comparisons for N+1 rows, including the initial boundary read from `Build.sensors`; amended 2026-12-18 from 287 comparisons for 288 rows, which left the initial boundary unscored). Bucket readings include the initial sample and use substep trapezoids (288 buckets). Oracle: `sysid/fidelity.py::align_predictions` (line 174) applied to a ramp fixture whose correct alignment is analytic. Negative control: shift predictions by one row; it must fail. The trial scorer's exclusion of row 0 is not accepted: the initial boundary is scored.

**G2 Frozen-fit held-out error.** Replays held-out inputs with the frozen vector and reports RMSE and peak error per sensor in its declared unit, with zero held or invalid steps required. Oracle: an independent reference trajectory from the trial generator (`evaluator/generate.py`, scipy `solve_ivp` for the recycle case), not the build. Also checks that every fitted coordinate moves at least one sensor in a probe run; a fit path that matches nothing fails here. Scoring uses `sysid/calibration_residuals.py::replay_rmse_sum` with validity masks and failure counts (roadmap, milestone 2). Negative controls: a coordinate perturbed by 5 percent must fail; a fit path that is ignored must fail the probe.

**G3 Compiled and batched transition.** Requires `jax.jit(transition)` and `jax.vmap` over lanes, plus `lax.scan` over a horizon. Change one command in one lane; the other lanes must be unchanged within 1e-12, and the first changed sensor sample must match the oracle's first-affected boundary (tank: 30 s command, 32 s reading). Oracle: the first-affected index from the sampling rule, computed independently. Negative controls: a transition that calls Python `float()` or loops on values must fail to compile; a build whose lane 1 leaks into lane 0 must fail; a build that ignores `action` must fail. Repeats the blocked-outlet check (tank: 26.4 mL over 2 s at 4 V).

**G4 Water and tracer closure per vessel and plant.** For each interval and each scope, `inventory(N+1) - inventory(N) - sum(signed transfers) - declared sources = residual`, with transfers integrated. Plant scope excludes internal transfers. Oracle: the reference trajectory's integrated transfers, plus the closed-form check from `tests/medium/test_process_control_spill_accounting.py::test_mid_interval_spill_uses_accepted_integral` (line 71). Uses `conservation/balance.py::check_conservation` (line 20) with `valid` masks. Negative controls, each must fail: an omitted spill term; a reversed transfer sign; endpoint rate times `dt` (the R-2 Elm error); an ETDRK4 build whose ledger weights are RK4 (roadmap M5d item 10: rate `10x`, `dt=1`, ledger 1.712 against state change 0.99995).

**G5 Spill across a crossing partway through an interval.** A fixture where inventory crosses capacity mid-interval. The spill must equal the integral of the excess after the crossing time. Closed form: 11.8 m³ at a 12 m³ crest with net inflow 0.5 m³/min gives 0.3 m³ spill in one minute. Oracle: scipy split at the crossing (`evaluator/generate.py` in recycle-blind). Negative controls: clip without booking spill (standalone Moss); use the final rate for the whole minute (Elm); both must fail.

**G6 Sensor-delay isolation.** Change only sensor lag or delay in open loop. Every physical state, transfer and inventory must be unchanged within 1e-5, and the sensor outputs must differ. Negative control: a build that draws outflow from a predicted sensor (both tank SDK builds, which reproduce their whole 1.5 mm error this way) must fail. The sensor set is taken from the build's declared sensors, not by index. The recycle `check.py` currently deletes index 4 only (LT11) and compares LT12 as physical; that must be fixed when the gate is ported.

**G7 Fault injection (suite self-test).** Run on the reference build with deliberate faults, each of which must be rejected at build or must fail a gate: depth returned as volume (Iris); period 2 minutes against 2 s data (roadmap M5d item 7); L/min used for m³/h; LT11 and LT12 swapped; two nodes reading `q_outlet`; a mistyped fit path; command in V with a 10x scale error; sensor delay given in seconds where hours are expected. The gate passes only if every fault is detected. An undetected fault fails the gate and blocks the suite, not just the build.

**G8 Interval accounting.** Counts pass, held, invalid, failed and unavailable intervals per gate. The counts are recomputed independently from raw per-step status. `exogenous_valid` means finite input; the optional `exogenous_in_range` plausibility diagnostic does not count a finite range excursion as invalid. Negative controls: injected NaN exogenous must count as invalid, not pass; a build that holds the last good sensor while reporting `held=False` must be counted as held.

### 3. Out of scope

- Controllers, RL, controller ranking and site fidelity (roadmap milestones 5 and 6).
- Equipment catalog and authoring layer (M5e). G2 oracle conversion into build-native units is part of this acceptance contract.
- Fixing the defects the gates expose (M5d); this ADR only requires that their reproductions fail.
- Performance and benchmark validation suites.
- The blind-trial protocol itself (roadmap milestone 4).

## Consequences

The suite gives one gate set for SDK and standalone arms. Its first run against the existing SDK wrapper will report G4 as unavailable (no integrated transfers) and G3 may fail on initial-state handling, which is the intended outcome until M5e item 6 lands.

The oracles are independent of the build but are written by the same author as the trial evaluators. Their scipy references are secondary evidence and must be reviewed separately from the build under test.

Thresholds are inherited from synthetic trials and apply to those fixtures only. They do not qualify a model for a site.

### Open questions

1. Where does the public suite live? Decided (Andy, 2026-12-18): in `process_control.acceptance`, with plant-specific oracles kept as test fixtures beside it. The SDK must not import benchmarks, and this package is generic. A `process_control.acceptance` module would need oracles that are plant-specific; they could live in fixtures beside the trials instead.
2. Should batched and unbatched results be bit-identical or within 1e-12? G3 assumes the latter.
3. Does `Handle` register as a JAX pytree, so the wrapper can pass it through `jit`? This needs verification in `model.py`.
4. Should the suite require explicit initial conditions in the adapter, or accept them only through parameters, as the SDK does today?
5. The tank and recycle thresholds were proposed by their evaluators. Should they be replaced by physical tolerances, such as the instrument resolution?
6. Oracle generators use scipy. Does the rule "build in pure JAX" apply to oracles as well? Current answer: no, oracles may use scipy, but must not share code with the build.

## Accepted decisions (2026-12-20)

- A gate is `not_applicable` only when the evaluator explicitly declares it with a nonempty reason. It conflicts with configuring that gate. The suite never infers it from absent data. Overall PASS requires every gate to pass or be explicitly not applicable; an unavailable gate remains blocking.
- G2 scores sensor rows and named state paths at all N+1 boundaries. State paths are tuples of pytree keys. `HeldoutInput.state_units` gives each state's build-native unit; sensor and state oracle rows, RMSE limits and peak limits are converted from declared threshold units through the unit registry. Unknown or dimensionally incompatible units raise `ValueError` when `AcceptanceConfig` is built.
- G5 accepts independent spill values for each interval or one total over a half-open interval range. It still checks spill transfer closure and status for every selected interval.
- G8 requires a positive motion tolerance for each always-changing sensor. A declared plateau range exempts motion scoring and held inference when every always-changing sensor is in a declared plateau for that interval; repeats elsewhere remain held.
- G7 uses one `FaultMutation` specification for built-in and custom faults. A custom fault is a named `Build -> Build` transform; the standard helpers cover sensor gain and offset, transfer sign, dropped spill, sensor feedback into an action and a one-boundary sensor shift. The runner applies each mutation to the configured build and reruns its configured gates.

## Runner (2026-12-18)

`process_control.acceptance.run_acceptance` runs all eight gates from one `AcceptanceConfig`. The shared inputs (build, parameter vector, initial values, actions, exogenous schedule, key) are required. Each gate's own inputs are an optional field: `boundary`, `heldout`, `batched`, `closure`, `spill`, `delay`, `accounting` and `faults`. A gate whose field is `None` reports UNAVAILABLE with `not configured: set AcceptanceConfig.<field> (<InputType>)`. The runner adds no gate logic, and it defines no defaults for per-gate thresholds or oracles. The overall verdict is FAIL if any gate fails, otherwise UNAVAILABLE if any gate is unavailable, otherwise PASS. `AcceptanceReport.to_markdown()` renders the table for REPORT.md.

```python
report = run_acceptance(
    AcceptanceConfig(
        build=build, params=params, initial=initial, actions=actions, exogenous=exogenous, key=key,
        boundary=BoundaryInput(rows=recorded, tolerance=1e-4),
        closure=ClosureInput(scopes=SCOPES, thresholds={"water": 1e-4}),
        ...,  # heldout, batched, spill, delay, accounting, faults
    )
)
print(report.to_markdown())
```

G7 runs its fault cases after the other gates and uses their results as the reference. Build each fault case's run with `faults=None` so that it does not recurse.
