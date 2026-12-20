# Acceptance quickstart

For an engineer with a standalone JAX plant model who wants to check it with the acceptance suite. You write a class that follows the Build shape, declare the parameters, and call `run_acceptance`. The suite scores the model against recorded data; it does not fit or change it.

The example is one tank with an overflow, a gravity drain and a level sensor behind a first-order lag. Every `python` block on this page runs in order under `tests/small/test_process_control_acceptance_quickstart.py`, which asserts that the overall verdict is PASS.

## What the suite checks

Each gate reports `pass`, `fail`, `unavailable` or `not_applicable`. `unavailable` means the configured gate could not run and blocks acceptance. `not_applicable` is an explicit evaluator decision with a nonempty reason; it is not inferred from missing data.

- **G1 Boundary alignment.** A wrong boundary count, or readings shifted in time from the recorded rows, including the initial boundary.
- **G2 Held-out error.** Predictions outside per-sensor and named state-path limits, and a fitted parameter that moves no sensor. Oracle rows and error limits are converted from their declared units to the build's native units.
- **G3 Compiled and batched transition.** A transition that does not trace under `jit`, `vmap` and `scan`, lanes that depend on each other, and a command with no effect or an effect that arrives too early.
- **G4 Inventory closure.** Mass created or destroyed by a missing or sign-flipped transfer, or by transfers estimated from endpoint rates.
- **G5 Spill across a crossing.** Overflow clipped without being booked, booked at the wrong rate, or inconsistent with the per-interval or cumulative independent spill oracle.
- **G6 Sensor-delay isolation.** A change to a sensor lag alone that changes the physical state.
- **G7 Fault injection.** Deliberately faulted builds must each fail some gate. This tests the suite itself.
- **G8 Interval accounting.** Held, invalid or failed intervals reported wrongly. Explicit plateau ranges exempt only the motion check; repeats outside them still count as held.

## Write the build

No base class is needed. `run_acceptance` uses:

- `sensor_units`, `transfer_units`: unit labels per sensor and per transfer key.
- `initial_state(params, initial)`: the state at boundary 0. `params` is the flat parameter array.
- `compile(params)`: returns `transition(state, action, exogenous, key) -> Step`. It must be pure JAX.
- `sensors(state)`: readings at a boundary, without advancing.
- `inventories(state)`: the inventory per scope, such as `tank.water`.

A `Step` holds the next state, the sensor readings, the signed transfers over the interval (positive into the scope), and the status flags `held`, `sensors_valid`, `exogenous_valid` and `plant_valid`. A missing flag makes the gate unavailable. Bound-model steps also report `exogenous_in_range` as a plausibility diagnostic; it does not make a finite input invalid.

The keyword arguments of `Tank` inject the faults G7 uses; the defaults are the reference model.

```python
import jax
import jax.numpy as jnp

from process_control.acceptance import Step

AREA = 2.0  # m2
CAPACITY = 0.4  # m3, overflow crest
DT = 2.0  # s per interval
SUBSTEPS = 20
TANK_TRANSFERS = ("tank.inflow", "tank.outflow", "tank.spill")


class Tank:
    """One tank: gravity drain, overflow at CAPACITY, level sensor behind a first-order lag."""

    sensor_units = {"level": "m"}
    transfer_units = {"tank.inflow": "m3", "tank.outflow": "m3", "tank.spill": "m3"}

    def __init__(self, *, sensor_scale=1.0, drain_from_sensor=False, area_scale=1.0):
        self.sensor_scale = sensor_scale
        self.drain_from_sensor = drain_from_sensor
        self.area_scale = area_scale

    def initial_state(self, params, initial):
        return (AREA * initial["level"], initial["level"])  # (volume m3, lagged level m)

    def sensors(self, state):
        return {"level": state[1] * self.sensor_scale}

    def inventories(self, state):
        return {"tank.water": state[0]}

    def compile(self, params):
        outlet = params[0] / 3600.0  # m3/s per sqrt(m)
        tau = params[1] * 3600.0  # s
        area = AREA * self.area_scale

        def transition(state, action, exogenous, key):
            del exogenous, key
            volume, lagged = state
            q_in = action["inflow"] / 3600.0

            def substep(carry, _):
                volume, lagged, drained, spilled = carry
                head = lagged if self.drain_from_sensor else volume / AREA
                q_out = outlet * jnp.sqrt(jnp.maximum(head, 0.0))
                pre = volume + DT / SUBSTEPS * (q_in - q_out)
                spill = jnp.maximum(pre - CAPACITY, 0.0)
                volume = pre - spill
                lagged = lagged + DT / SUBSTEPS * (volume / area - lagged) / tau
                return (volume, lagged, drained + DT / SUBSTEPS * q_out, spilled + spill), None

            zero = jnp.zeros(())
            (volume, lagged, drained, spilled), _ = jax.lax.scan(
                substep, (volume, lagged, zero, zero), None, length=SUBSTEPS
            )
            finite = jnp.all(jnp.isfinite(jnp.stack([volume, lagged])))
            status = {
                "held": jnp.array(False),
                "sensors_valid": finite,
                "exogenous_valid": jnp.array(True),
                "plant_valid": finite,
            }
            transfers = {"tank.inflow": q_in * DT, "tank.outflow": -drained, "tank.spill": -spilled}
            return Step((volume, lagged), self.sensors((volume, lagged)), transfers, status)

        return transition
```

## Declare parameters

Each parameter is a `Coordinate(path, value, unit, low, high, source)`. A `ParameterVector` pairs the coordinates with a flat array in the same order.

- `unit` must be a label from `process_control/unit_registry.py`, such as `m`, `m3`, `m3/h`, `L/min`, `h`, `s`, `V`, `kg` or `mg/L`. An unknown label raises when the vector is built. The registry checks the label, not the physics: `L/min` where the equation expects `m3/h` is accepted and gives wrong flows.
- `low` and `high` bound the range. G2 steps each coordinate inside it, and a coordinate that cannot be stepped makes G2 unavailable.
- `source` is required. Name the datasheet or fit report.

Unit labels are the keys of `UNIT_REGISTRY` in `process_control.unit_registry`. List them with `sorted(UNIT_REGISTRY)`, or check one with `unit_definition(label)`, which raises on an unknown label. The registry's spellings:

- Volume is `m3`, not `m^3`.
- Area is `m2`.
- Flow includes `m3/h`, `m3/d`, `m3/min`, `m3/s`, `L/h`, `L/min` and `mL/s`.
- Current is `mA`, with its own current dimension; it cannot be used as a level without an explicit measurement transform.
- Dimensionless values are `dimensionless`, `fraction`, `%`, `mol/mol` or `ppmv`, not `1`.

For SDK `Plant` measurements with a single-valued reference, the reference owns the source unit. `Plant.bind` rejects a dimension mismatch and converts a compatible reading into the measurement's declared unit. State references require a unit when their equipment has no state schema; holdup volume and identity-chart amount coordinates derive theirs from the equipment and component schema. Scale references require an output unit, while interval integrals derive their unit from the ledger rate. A `TupleReference` feeds multiple values to a sensor instrument, which defines the scalar reading unit.

The "nearest known unit" in the error is a string match, so it can mislead: `1` suggests `h-1`.

## Configure run_acceptance

`AcceptanceConfig` takes the shared inputs (`build`, `params`, `initial`, `actions`, `exogenous`, `key`) and one optional input per gate.

| Gate | Name | Field | Input type | What it needs |
|---|---|---|---|---|
| G1 | boundary alignment | `boundary` | `BoundaryInput` | recorded `rows` (N+1 per sensor) and a `tolerance` |
| G2 | held-out error | `heldout` | `HeldoutInput` | held-out sensor and named state rows (N+1 boundaries), per-target units and limits; state paths are tuples of tree keys |
| G3 | batched transition | `batched` | `BatchedInput` | `lanes` (at least 2), `changed_lane`, `change_index`, `command`, `delta`, `first_affected` (boundary index; 0 is the initial state) |
| G4 | inventory closure | `closure` | `ClosureInput` | `scopes` mapping each inventory to its transfer keys, and `thresholds` keyed by basis |
| G5 | mid-interval spill | `spill` | `SpillInput` | a crossing schedule, half-open interval range, and either per-interval spill values or one cumulative oracle value |
| G6 | sensor-delay isolation | `delay` | `DelayInput` | `delayed`, a vector that differs only in sensor coordinates, plus `sensor_paths` and `measurement_sensors` |
| G7 | fault injection | `faults` | `FaultInput` | named `FaultMutation` build transforms; each faulted build must fail at least one available gate |
| G8 | interval accounting | `accounting` | `AccountingInput` | `always_changing` sensors, positive per-sensor motion tolerances, and optional declared plateau ranges |

A `None` input makes its gate `unavailable` with `not configured: set AcceptanceConfig.<field> (<InputType>)`. Use `not_applicable={"G5": "reason"}` only when the evaluator declares that a gate does not apply. The overall verdict is PASS when every gate passes or is explicitly not applicable; an unavailable gate yields UNAVAILABLE. G7 checks that every available reference gate passes and every injected fault fails at least one gate; unavailable gates do not block this self-test.

The example configures all eight gates. Its recorded rows come from `replay`, a NumPy replay of the same equations that stands in for plant or historian data. Real G2 runs need a held-out schedule the fit did not see; this example reuses one for brevity.

```python
import jax
import jax.numpy as jnp
import numpy as np

from process_control.acceptance import (
    AcceptanceConfig, AccountingInput, BatchedInput, BoundaryInput, Build, ClosureInput, Coordinate, DelayInput,
    FaultInput, FaultMutation, HeldoutInput, ParameterVector, SensorThreshold, SpillInput, run_acceptance,
    drop_spill, sensor_gain, sensor_offset, sensor_to_action, shift_sensor_boundary, transfer_sign,
)

HORIZON = 10
OUTLET, LAG = 36.0, 0.02  # m3/h at 1 m head, h
LEVEL0, RUN_INFLOW = 0.1, 36.0  # m, m3/h; the run stays below CAPACITY
CROSSING_LEVEL, CROSSING_INFLOW = 0.195, 72.0  # one interval that overflows


def replay(level0: float, inflow: float, steps: int) -> tuple[np.ndarray, float]:
    """Recorded-data stand-in: a NumPy replay of the same equations, sharing no code with Tank.

    Returns the lagged level at each boundary and the total spill.
    """
    volume, lagged, spilled = AREA * level0, level0, 0.0
    levels = [lagged]
    for _ in range(steps):
        for _ in range(SUBSTEPS):
            q_out = OUTLET / 3600.0 * np.sqrt(max(volume / AREA, 0.0))
            volume += DT / SUBSTEPS * (inflow / 3600.0 - q_out)
            spill = max(volume - CAPACITY, 0.0)
            volume -= spill
            spilled += spill
            lagged += DT / SUBSTEPS * (volume / AREA - lagged) / (LAG * 3600.0)
        levels.append(lagged)
    return np.array(levels), spilled


def coordinates(lag: float) -> ParameterVector:
    return ParameterVector(
        jnp.array([OUTLET, lag]),
        (
            Coordinate("tank.outlet", OUTLET, "m3/h", 0.0, 3600.0, "illustrative example"),
            Coordinate("sensor.lag", lag, "h", 0.0, 1.0, "illustrative example"),
        ),
    )


params = coordinates(LAG)
delayed = coordinates(2 * LAG)
rows = {"level": jnp.asarray(replay(LEVEL0, RUN_INFLOW, HORIZON)[0])}
expected_spill = replay(CROSSING_LEVEL, CROSSING_INFLOW, 1)[1]


def configure(build: Tank, faults: FaultInput | None = None) -> AcceptanceConfig:
    return AcceptanceConfig(
        build=build,
        params=params,
        initial={"level": jnp.asarray(LEVEL0)},
        actions={"inflow": jnp.full((HORIZON,), RUN_INFLOW)},
        exogenous={},
        key=jax.random.key(0),
        boundary=BoundaryInput(rows=rows, tolerance=1e-4),
        heldout=HeldoutInput(rows=rows, thresholds={"level": SensorThreshold("m", rmse=0.002, peak=0.005)}),
        batched=BatchedInput(lanes=2, changed_lane=1, change_index=0, command="inflow", delta=1.0, first_affected=1),
        closure=ClosureInput(scopes={"tank.water": TANK_TRANSFERS}, thresholds={"water": 1e-4}),
        spill=SpillInput(
            initial={"level": jnp.asarray(CROSSING_LEVEL)},
            actions={"inflow": jnp.asarray([CROSSING_INFLOW])},
            exogenous={},
            inventory="tank.water",
            transfer_keys=TANK_TRANSFERS,
            spill_key="tank.spill",
            interval_range=(0, 1),
            threshold=0.002,
            expected_spills=(expected_spill,),
        ),
        delay=DelayInput(delayed=delayed, sensor_paths=["sensor.lag"], measurement_sensors=["level"]),
        accounting=AccountingInput(always_changing=["level"], motion_tolerances={"level": 1e-12}),
        faults=faults,
    )


def double_area(_build: Build[dict[str, jax.Array]]) -> Build[dict[str, jax.Array]]:
    return Tank(area_scale=2.0)


reference_build = Tank()
faults = FaultInput(
    mutations=(
        sensor_gain(reference_build, "level", 1000.0),
        sensor_offset(reference_build, "level", 0.1),
        transfer_sign(reference_build, "tank.spill"),
        drop_spill(reference_build, "tank.spill"),
        sensor_to_action(reference_build, "level", "inflow"),
        shift_sensor_boundary(reference_build, "level"),
        FaultMutation("area doubled in level calculation", double_area),
    )
)
report = run_acceptance(configure(reference_build, faults))
print(report.to_markdown())
```

## Read the report

`report.to_markdown()` prints the overall verdict and one row per gate. For the example, as printed by the run above:

```text
Overall: **pass**

| Gate | Verdict | Worst case | Threshold | Intervals | Reason |
|---|---|---|---|---|---|
| G1 boundary alignment | pass | 2.98e-08 | 0.0001 | 11 evaluated, 0 held, 0 invalid, 0 failed | all 11 boundaries align within 0.0001 |
| G2 held-out error | pass | 8.1e-06 | 1 | 10 evaluated, 0 held, 0 invalid, 0 failed | all 11 boundaries within limits; worst level at 0.00 of its limit; every coordinate moves a named sensor (weakest tank.outlet by 0.000212) |
| G3 batched transition | pass | 0 | 1e-12 | 40 evaluated, 0 held, 0 invalid, 0 failed | lanes isolated within 1e-12; first change at boundary 1 |
| G4 inventory closure | pass | 1.13e-07 | 0.0001 | 10 evaluated, 0 held, 0 invalid, 0 failed | 1 scopes close over 10 intervals; worst 1.13e-07 in tank.water at interval 8 |
| G5 mid-interval spill | pass | 8.57e-08 | 0.002 | 1 evaluated, 0 held, 0 invalid, 0 failed | spill 0.0210767 matches oracle 0.0210767 and closes within 0.002 |
| G6 sensor-delay isolation | pass | 0 | 1e-05 | 20 evaluated, 0 held, 0 invalid, 0 failed | 4 physical quantities agree within 1e-05; sensors ['level'] moved |
| G7 fault injection | pass | - | - | 7 evaluated, 0 held, 0 invalid, 0 failed | all 7 faults detected and the reference build passes |
| G8 interval accounting | pass | - | - | 10 evaluated, 0 held, 0 invalid, 0 failed | all 10 intervals agree with the readings; reported and recomputed held/invalid/failed are (0, 0, 0) and (0, 0, 0) |
```

- **Overall** is FAIL if any gate fails, otherwise UNAVAILABLE if any gate is unavailable, otherwise PASS. Explicitly not-applicable gates do not block PASS.
- **Worst case** and **Threshold** are the measure and its limit. G2 reports the worst ratio of error to limit, where 1 or less passes.
- **Reason** is the first thing to read when a gate fails: it names the disagreeing interval, the worst error, or the undetected fault.

## Three common mistakes

1. **Units.** G2 thresholds and oracle rows carry units and are converted to each build target's native unit. Declare state units in `HeldoutInput.state_units`; incompatible dimensions make G2 unavailable.
2. **Boundary 0.** Return N+1 boundaries: the initial state, then one per interval. G1 reads boundary 0 from `sensors(initial_state)`, so do not supply it separately. A recorded array with N rows makes G1 and G2 report FAIL with `build returned 11 boundaries but recorded rows are [10]`. The model always returns N+1 boundaries here, so check the rows.
3. **Lane coupling.** Each lane must depend only on its own state and actions. A Python `float()` or an `if` on a traced value fails to trace, which G3 reports as a FAIL with `transition did not trace`. A reduction across lanes passes tracing but fails the isolation check.

## G2 start state

G2 starts from `initial`, the same state the other gates use. Boundary 0 is the model's own `sensors(initial_state(...))`, and each later boundary is the model's prediction from its previous state. The recorded rows are compared with this free run; they never reset the state. So `initial` must be the state at boundary 0 of the held-out schedule, and sensor and state rows must hold N+1 values for that schedule. State paths are tuples of keys into the state pytree, and `state_units` maps each path to the build's native unit. Oracle rows and limits are converted from the threshold unit to that native unit before scoring.

## Numeric precision

The suite does not enable 64-bit floats and does not check the dtype. Runs use JAX's default float32 unless the caller turns on x64. The quickstart passes in float32 because its tolerances are loose. Its G1 worst case is 3e-8 in float32 and 0 with x64, and its G2 worst case is 8e-6 in float32 and 0 with x64. A G1 tolerance of 1e-9 would fail this example in float32.

Recommendation: for tolerances at or below about 1e-6, run the whole check in float64, with `with jax.enable_x64(True):` around building the model, the parameters and `run_acceptance`. Arrays keep the dtype they were created with, so set x64 before creating them. The larger acceptance tests in this package do the same. G3 compares lanes for exact equality, so its 1e-12 limit does not depend on precision.

## Closure scopes from a bound model

`BoundModelBuild`, in `process_control.acceptance.bound_model`, derives closure scopes and transfer keys from the flowsheet, so they do not need to be listed by hand. For each variable holdup:

- The water scope `<holdup>.water` is in m3. Each component whose basis is a concentration gets its own scope, `<holdup>.<component>`, in the amount unit of its ledger rate.
- Each inlet port adds a positive transfer for every scope, keyed `<scope>.in.<port>`. It reads the rate from the upstream ledger: `volume` for water, the component name otherwise. A missing rate raises when the build is made.
- Each outlet port adds a negative transfer for every scope whose rate the outlet ledger has, keyed `<scope>.out.<port>`. A scope with no outlet rate gets nothing from that port. A scope with no transfers at all is unavailable at G4.
- Recycle and spill need no special handling. A recycle is an inlet port fed from another node's outlet, and a spill is an outlet port. Both become transfers under the holdup's scopes, so they close automatically.

To read the derived scopes, use `build.closure_scopes` and `build.transfer_units`, and pass the scopes to `ClosureInput`. Extra scopes or transfer routes go in `additional_inventory_specs` and `additional_transfer_routes`. They cannot redefine a holdup's scope, and transfer keys must be unique.

## Fault mutations

G7 applies each `FaultMutation(name, transform)` to the configured build and runs the same configured gates against the result. A custom fault is a named `Build -> Build` transform, just like a built-in mutation; it does not run the suite itself. The helpers `sensor_gain`, `sensor_offset`, `transfer_sign`, `drop_spill`, `sensor_to_action` and `shift_sensor_boundary` create standard mutations. Mutation names must be unique.

`transfer_sign` and `drop_spill` change only the reported `Step.transfers` value. They leave the transition state and sensors unchanged, so they test whether G4 or G5 detects a ledger error rather than a physical-model error.
