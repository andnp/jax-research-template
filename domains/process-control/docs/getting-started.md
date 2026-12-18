# Build and replay an equalization tank

This guide builds an equalization tank directly from SDK units and wires its flowsheet from illustrative
datasheet values shown below. They are example inputs, not values attributed to a real vendor. Replace
each with the value and locator (document title, revision, page or table) from your plant's datasheet.
The historian is a synthetic, in-memory example; it contains no plant or customer records. Install the
extra with `uv run --extra historian python path/to/your_script.py` (or
`python -m pip install 'process-control[historian]'`). This example includes point-sampled sensor
readings at grid boundaries. `load_historian` keeps each reading at its timestamp; replay interval i
uses the exogenous row at boundary i and predicts its sensor at the next boundary. Rule 1 aligns that
prediction to recorded row i + 1 and drops the unmatched last prediction. For bucket-averaged sensor
data, set `SamplingKind.BUCKET`; Rule 1 compares the bucket mean to the composite trapezoid over the
model's nominal-substep readings. The initial model sensor reading supplies the first interval's start.
The method and substep count are recorded in the fidelity result. Replace the 5 cm synthetic Rule 1
limit with the acceptance limit agreed for the plant.

The tank uses a variable-volume holdup and a fixed-capacity overflow. The generic inventory balance is
documented by the `CITATION_EXCEPTION` in `process_control.units.holdup`; the installation-specific
geometry, capacity, minimum level, and pump envelope come from the datasheet.
The spill and draw diagnostics record integrated amounts in m³. A mid-interval overflow or
pump interlock changes the delivered volume. Use the accepted integral even when the endpoint rate looks plausible.
The 0.002 m³ balance tolerance allows for single-precision rounding on this tank.
Ports and component units
are declared explicitly below so the flowsheet can validate the wiring.

```python
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import math

import jax
import jax.numpy as jnp
import polars as pl
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.conservation.balance import check_conservation
from process_control.conservation.transfers import liquid_transfer_ledger
from process_control.fields import PrescribedContext
from process_control.flowsheet import FlowsheetReport, Node, Port, build_flowsheet
from process_control.historian import HistorianMap, TagBinding, load_historian
from process_control.instrumentation import (
    InputSignalSpec,
    Instrumentation,
    IntervalIntegral,
    PassthroughInstrument,
    LevelSensor,
    LevelSensorParams,
    SensorBinding,
)
from process_control.inventory import HoldupState
from process_control.model import ExogenousSpec, FieldSpec, Interface, SensorSpec, bind
from process_control.provenance import Decision, make_provenance
from process_control.sysid.calibration_residuals import replay_rmse_sum
from process_control.sysid.fidelity import (
    BlockCheckSpec,
    FidelityMetric,
    FidelityReport,
    Rule1Tolerance,
    align_predictions,
    check_rule1_block,
    render_fidelity_report,
)
from process_control.sysid.runner import replay_bound_model
from process_control.sysid.trace import SamplingKind
from process_control.sysid.windows import TraceWindow
from process_control.units.holdup import HoldupParams, OverflowLaw, VariableHoldup, holdup_policy

# Replace every example value below with the cited plant datasheet.
datasheet = {
    "source_locator": "TODO: document title, revision, page or table",
    "tank_area_m2": 96.0,
    "minimum_level_m": 0.5,
    "overflow_level_m": 3.6,
    "maximum_level_m": 4.0,
    "minimum_pump_flow_m3_h": 50.0,
    "maximum_pump_flow_m3_h": 400.0,
    "maximum_inlet_flow_m3_h": 600.0,
    "initial_level_m": 3.0,
    "outlet_setpoint_m3_h": 300.0,
    "rule1_tolerance_m": 0.05,
}
# For a vertical cylinder, calculate the area as pi * diameter_m**2 / 4.
# Run `git rev-parse HEAD` in the source checkout and paste its output here before archiving the report.
git_sha = "replace-with-output-of-git-rev-parse-HEAD"
if datasheet["source_locator"].startswith("TODO:") or git_sha.startswith("replace-"):
    raise ValueError("replace datasheet and git SHA placeholders before generating provenance")
# Model integration uses hours to match flow units of m3/h.
dt_s = 300.0
control_period_h = dt_s / 3600.0
tank_area_m2 = datasheet["tank_area_m2"]
minimum_level_m = datasheet["minimum_level_m"]
overflow_level_m = datasheet["overflow_level_m"]
maximum_level_m = datasheet["maximum_level_m"]
minimum_pump_flow_m3_h = datasheet["minimum_pump_flow_m3_h"]
maximum_pump_flow_m3_h = datasheet["maximum_pump_flow_m3_h"]
maximum_inlet_flow_m3_h = datasheet["maximum_inlet_flow_m3_h"]
schema = ComponentSchema(
    names=("inert",),
    particulate=(False,),
    tss_factor=(0.0,),
    bases=(ComponentBasis("kg/m3", Quantity.PROXY, "inert"),),
)
tank = VariableHoldup(
    schema,
    inlets=("inlet",),
    draws=("outlet",),
    overflow="overflow",
    overflow_law=OverflowLaw.CAPACITY,
    context=PrescribedContext(pressure_pa=101325.0),
)
flowsheet = build_flowsheet(
    {
        "tank": Node(
            tank,
            HoldupParams(
                v_min_m3=tank_area_m2 * minimum_level_m,
                capacity_m3=tank_area_m2 * overflow_level_m,
            ),
            inputs={"q_outlet": "q_outlet", "temperature_k": "temperature"},
            policy=holdup_policy(tank),
        )
    },
    ledgers=(
        liquid_transfer_ledger("spill", Port("tank", "overflow"), schema),
        liquid_transfer_ledger("draw", Port("tank", "outlet"), schema),
    ),
    connections=(),
    inlets={"inlet": Port("tank", "inlet")},
    outlets={"outlet": Port("tank", "outlet"), "overflow": Port("tank", "overflow")},
)

def read_level(
    plant: Mapping[str, object],
    inlets: Mapping[str, object],
    inputs: Mapping[str, jax.Array],
    report: FlowsheetReport,
) -> jax.Array:
    del inlets, inputs, report
    state = plant["tank"]
    assert isinstance(state, HoldupState)
    return state.volume_m3 / tank_area_m2

instrumentation = Instrumentation(
    sensors={
        "level": SensorBinding(LevelSensor(), "tank.level", "level_sensor", (), "m", read_level),
        "draw": SensorBinding(PassthroughInstrument(), "ledger.draw.volume", "draw", (), "m3",
                              IntervalIntegral("draw", "volume")),
        "spill": SensorBinding(PassthroughInstrument(), "ledger.spill.volume", "spill", (), "m3",
                               IntervalIntegral("spill", "volume")),
    },
    actuators={},
    loops={},
    signals={
        "q_outlet": InputSignalSpec((), "m3/h"),
        "temperature": InputSignalSpec((), "K"),
    },
    default_params={
        "spill": None,
        "draw": None,
        "level_sensor": LevelSensorParams(
            t90=jnp.asarray(0.0),
            low=jnp.asarray(minimum_level_m),
            high=jnp.asarray(maximum_level_m),
            noise_std=jnp.asarray(0.0),
        )
    },
)
stream_fields = {
    "flow": FieldSpec((), "m3/h", 0.0, maximum_inlet_flow_m3_h),
    "components": FieldSpec((1,), ("kg/m3",), (0.0,), (10.0,)),
    "temperature_k": FieldSpec((), "K", 273.0, 330.0),
    "pressure_pa": FieldSpec((), "Pa", 80000.0, 120000.0),
}
specs = Interface(
    actions=(),
    exogenous=(
        ExogenousSpec("inlet", "inlet", fields=stream_fields),
        ExogenousSpec("temperature", "temperature", (), "K", 273.0, 330.0),
        ExogenousSpec(
            "q_outlet",
            "q_outlet",
            (),
            "m3/h",
            minimum_pump_flow_m3_h,
            maximum_pump_flow_m3_h,
        ),
    ),
    sensors=(
        SensorSpec("level", (), "m", minimum_level_m, maximum_level_m, "level"),
        SensorSpec("draw", (), "m3", 0.0, maximum_pump_flow_m3_h * control_period_h, "draw"),
        SensorSpec("spill", (), "m3", 0.0, maximum_inlet_flow_m3_h * control_period_h, "spill"),
    ),
)

def initial_state(params, inlets):
    del params, inlets
    initial_volume_m3 = tank_area_m2 * datasheet["initial_level_m"]
    return {"tank": tank.initial_state(initial_volume_m3, jnp.asarray([initial_volume_m3]))}

model = bind(
    flowsheet,
    instrumentation,
    specs,
    control_period=control_period_h,
    # Four internal integration steps per historian interval.
    substeps=4,
    initial_state=initial_state,
    # Boundary modes start inactive; policy events enable them when a boundary is reached.
    initial_modes={"tank.capacity_active": False, "tank.draw_interlock": False},
)

# Generate one day of synthetic historian rows on a UTC grid.
start = datetime(2026, 1, 1, tzinfo=UTC)
n_rows = int(24 * 3600 / dt_s)
times = [start + timedelta(seconds=dt_s * row) for row in range(n_rows)]
inlet_flows_m3_h = [
    350.0 + 200.0 * math.sin(2.0 * math.pi * row * dt_s / 86400.0)
    for row in range(n_rows)
]
outlet_flows_m3_h = [datasheet["outlet_setpoint_m3_h"]] * n_rows
capacity_m3 = tank_area_m2 * overflow_level_m
minimum_volume_m3 = tank_area_m2 * minimum_level_m
volume_m3 = tank_area_m2 * datasheet["initial_level_m"]
recorded_levels_m = []
for inlet_flow, outlet_flow in zip(inlet_flows_m3_h, outlet_flows_m3_h, strict=True):
    recorded_levels_m.append(volume_m3 / tank_area_m2)
    volume_m3 += (inlet_flow - outlet_flow) * control_period_h
    volume_m3 = min(max(volume_m3, minimum_volume_m3), capacity_m3)
frame = pl.DataFrame(
    {
        "time": times,
        "inlet_flow": inlet_flows_m3_h,
        "components": [1.0] * n_rows,
        "inlet_temperature": [293.15] * n_rows,
        "inlet_pressure": [101325.0] * n_rows,
        "temperature": [293.15] * n_rows,
        "outlet": outlet_flows_m3_h,
        "recorded_level": recorded_levels_m,
    }
)
mapping = HistorianMap(
    "time",
    dt_s,
    (
        TagBinding("inlet_flow", "m3/h", "exogenous.inlet.flow", "m3/h"),
        TagBinding("components", "kg/m3", "exogenous.inlet.components", "kg/m3", element_index=(0,)),
        TagBinding("inlet_temperature", "K", "exogenous.inlet.temperature_k", "K"),
        TagBinding("inlet_pressure", "Pa", "exogenous.inlet.pressure_pa", "Pa"),
        TagBinding("temperature", "K", "exogenous.temperature", "K"),
        TagBinding("outlet", "m3/h", "exogenous.q_outlet", "m3/h"),
        TagBinding(
            "recorded_level",
            "m",
            "sensor.level",
            "m",
            sampling_kind=SamplingKind.POINT,
        ),
    ),
)
trace = load_historian(frame, mapping, model.specs)
params = model.default_params()
replay = replay_bound_model(model, params, trace, jax.random.key(19))
failure_count = int(replay.arrays.failure_count)
failed_rows = (
    replay.arrays.status.held_last_good
    | ~replay.arrays.status.sensors_valid
    | ~replay.arrays.status.exogenous_valid
)
# Only this ideal instantaneous level sensor can stand in for physical inventory.
levels = jnp.append(replay.arrays.initial_sensors["level"], replay.arrays.predicted_sensors["level"])
water = check_conservation(
    levels * tank_area_m2,
    {"inlet": jnp.asarray(inlet_flows_m3_h) * control_period_h,
     "draw": -replay.arrays.predicted_sensors["draw"],
     "spill": -replay.arrays.predicted_sensors["spill"]},
    valid=~failed_rows & replay.arrays.status.plant_valid,
    atol=0.002,
)
print("Water balance failures:", int(jnp.sum(~water.passed)))
failed_row_indices = jnp.where(failed_rows)[0].tolist()
print("Replay failure rows:", failed_row_indices)
print("Held rows:", jnp.where(replay.arrays.status.held_last_good)[0].tolist())
print("Invalid sensor rows:", jnp.where(~replay.arrays.status.sensors_valid)[0].tolist())
print("Invalid exogenous rows:", jnp.where(~replay.arrays.status.exogenous_valid)[0].tolist())

aligned_level, aligned = align_predictions(
    replay.arrays.predicted_sensors["level"],
    trace.schema.measurements[0].sampling_kind,
    replay.arrays.initial_sensors["level"],
    replay.arrays.status.substep_sensors.get("level"),
)
level_errors = (aligned_level - trace.channels["recorded_level"]) / datasheet["rule1_tolerance_m"]
level_valid = trace.arrays.masks["observed:recorded_level"] & aligned
replay_score = replay_rmse_sum(
    level_errors[:, None], level_valid[:, None], failure_count=replay.arrays.failure_count
)
print("Normalized replay RMSE:", replay_score)

window = TraceWindow(0, trace.n_steps, int(level_valid.sum()), trace.n_steps)
rule1 = check_rule1_block(
    trace,
    replay,
    window,
    BlockCheckSpec(
        (
            Rule1Tolerance(
                signal="recorded_level",
                absolute=datasheet["rule1_tolerance_m"],
                relative=0.0,
            ),
        )
    ),
)
fidelity = FidelityReport(
    rule1,
    failure_count=failure_count,
    metrics=(FidelityMetric("replay_failures", float(replay.arrays.failure_count), "rows", trace.n_steps),),
)
data = frame.write_csv().encode()
provenance = make_provenance(
    data,
    ("process-control",),
    git_sha,
    (
        Decision(
            "tank_geometry",
            f"{datasheet['source_locator']}: footprint area is {tank_area_m2} m^2",
        ),
        Decision(
            "tank_capacity",
            f"{datasheet['source_locator']}: overflow level is {overflow_level_m} m",
        ),
        Decision("overflow_law", "fixed-capacity overflow represents the tank's high-level boundary"),
        Decision(
            "minimum_level",
            f"{datasheet['source_locator']}: inventory is clipped at {minimum_level_m} m",
        ),
        Decision(
            "sensor_alignment",
            "point samples at boundary i+1 are compared with prediction i at the interval end",
        ),
        Decision(
            "bucket_alignment",
            f"bucket means use a composite trapezoid over {model.substeps} nominal substeps; row zero uses the initial sensor reading",
        ),
    ),
)
assert provenance.data_sha256 == sha256(data).hexdigest()
artifact = (
    render_fidelity_report(fidelity)
    + "\n## Provenance\n\n```json\n"
    + json.dumps(asdict(provenance), indent=2, sort_keys=True)
    + "\n```\n"
)
print(artifact)
assert f"Replay failures: {failure_count}" in artifact
```

Use the normalized RMSE to rank calibration candidates. For multiple sensors, stack the
normalized errors and matching masks as columns. The score sums the per-sensor RMSEs.
Any failed replay step, missing sensor coverage across the entire window, or nonfinite
scored error yields NaN. Cross-entropy search excludes those candidates from elite updates.
A finite score still requires a separate acceptance check.

`Rule 1: PASS` means every compared sensor block has valid measured rows within its predeclared limits;
`FAIL` means at least one block has no valid rows or exceeds a limit. This synthetic point-sampled
example computes each recorded volume with explicit Euler mass balance over the same interval and clips
to both the minimum operating volume and overflow capacity; after alignment, its level predictions pass
the 5 cm Rule 1 tolerance. Replay failures are reported
separately. A failed row means the model did not commit a valid step: it held the last good state, produced
an invalid sensor, or received invalid exogenous input. Overflow itself is expected plant behavior and
does not count as a failed row. Inspect `failed_row_indices` alongside `replay.arrays.status.reason`,
`event_index`, `retries`, `completed_time_h`, `plant_valid`, `sensors_valid`, and `exogenous_valid` to
find the cause. Exogenous rows outside their `ExogenousSpec` bounds are invalid and appear in
`replay.arrays.status.exogenous_valid`; the declared inlet bound must cover the cited inlet envelope, not
the pump's separate operating range. A failed row at an overflow transition with valid inputs instead
points to an integration status; inspect the remaining status fields and overflow flow to confirm.

In the 96 m^2, 3.6 m overflow reproduction, same-row comparison peaked at 0.5396 m. Aligning point
samples to the next boundary while leaving the recorded balance clipped at zero still left a 0.5 m error:
the bound model enforces the declared 0.5 m minimum level. Clipping the explicit-Euler balance to both
`minimum_volume_m3` and `capacity_m3`, as this example does, and using point alignment reduced the maximum
error to 3.8 × 10⁻⁶ m with zero replay failures. The historian interval is `dt_s` seconds and the
model period is `dt_s / 3600` hours, so this reproduction did not have a seconds-to-hours unit slip.

`Rule1Tolerance(signal, absolute, relative)` allows an error of `absolute + relative × |recorded|` in the
signal's units. This example uses 5 cm as a synthetic demonstration; choose an agreed instrument accuracy
or commissioning limit before comparing real measurements. Historian column names are free to match the
source file; each `TagBinding` maps the column to an interface signal. This example marks `recorded_level`
as `SamplingKind.POINT`; use `SamplingKind.BUCKET` only when source documentation says a value is an
average over its row's half-open time bucket. `ExogenousSpec` bounds validate
historian values during replay; out-of-bound rows are marked invalid and contribute to replay failures.

For a bucket-mean sensor, set that tag's binding to `sampling_kind=SamplingKind.BUCKET`. Replay then
captures sensor readings at the model's nominal substep boundaries and Rule 1 applies the composite
trapezoid over them. The replay's initial sensor reading supplies the start for row zero.
`BlockCheckResult.averaging_method` records `composite-trapezoid` and the substep count. If the replay
has no initial sensor reading, row zero is masked. Record the choice and its linear-signal assumption
with the archived provenance.

For real work, replace the synthetic frame with historian data, cite each datasheet value, set Rule 1
tolerances from the acceptance basis before replay, and paste in the actual `git rev-parse HEAD` output.
The provenance record contains the data hash, installed package versions, supplied revision, and named
decisions; attach it to the archived fidelity artifact. `capacity_m3` is overflow level × tank area; the
maximum level only bounds the sensor span. The `LevelSensorParams` keywords are response time `t90`,
reporting limits `low` and `high`, and `noise_std`. The `initial_modes` keys name the holdup's overflow
and draw-interlock states. `substeps` is the number of internal integration steps within each control
period.
