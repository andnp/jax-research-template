# Build and calibrate a controlled vessel

This neutral example shows the authoring path with a commanded throttled draw on a synthetic vessel.
Its trace and fitted value are illustrative; substitute cited plant evidence for real studies. The
`Fitted` bounds describe a search range, not operating limits.

```python
import jax
import jax.numpy as jnp
import process_control as pc
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, ThrottledDraw, ThrottledDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

schema = ComponentSchema(("marker",), (False,), (0.0,), (ComponentBasis("g/m3", Quantity.PROXY, "marker"),))
area_m2 = 0.42
tank = VariableHoldup(
    schema, inlets=("inlet",), draws=("outflow",), held_draw_laws={"outflow": ThrottledDraw()},
    context=PrescribedContext(pressure_pa=101325.0),
)
draw = ThrottledDrawParams(
    pc.Fitted(0.38, (0.1, 1.4), unit="dimensionless", source="synthetic level trace"), 0.009, 2.5,
)
params = HoldupParams(0.0, PrismaticGeometry(area_m2), draw_law_params={"outflow": draw})
feed = pc.Equipment("Feed", FeedSource(schema, 293.15, 101325.0), None, finite_only_policy(), {
    "flow": pc.Setting(0.0, "m3/h"), "components": pc.Setting(1.0, "g/m3"),
})
equipment = pc.Equipment(
    "Vessel", tank, params, holdup_policy(tank),
    {"u_outflow": pc.Action("u_outflow", "dimensionless", 0.0, 1.0), "temperature_k": pc.Setting(293.15, "K")},
)
plant = pc.Plant(
    (feed, equipment),
    (pc.Transfer(pc.EquipmentPort("Feed", "out"), pc.EquipmentPort("Vessel", "inlet")),), {},
    {"outflow": pc.EquipmentPort("Vessel", "outflow")},
    (pc.Measurement(
        "level", pc.ScaleReference(pc.StateReference("Vessel", None, ("volume_m3",)), 1 / area_m2, "m"), "m", 0.0, 8.0,
    ),),
)
def initial_state(_params, _inlets):
    return {"Vessel": tank.initial_state(area_m2 * 3.0, jnp.zeros((1,)))}

model = plant.bind((4.0, "s"), 8, initial_state)
base = model.default_params(allow_unfitted=True)
space = plant.parameter_space()
fit_commands = jnp.array((0.19, 0.91, 0.37, 0.74))
def levels(coefficient, commands):
    fitted = space.decode(base, jnp.array((coefficient,)))
    state, sensors, _ = model.init(jax.random.key(0), fitted, {})
    def advance(state, command):
        next_state, values, _ = model.step(state, {"u_outflow": command}, {}, jax.random.key(1), fitted)
        return next_state, values["level"]
    _, predictions = jax.lax.scan(advance, state, commands)
    return jnp.concatenate((sensors["level"][None], predictions))

true_coefficient = 0.83
observed = levels(true_coefficient, fit_commands)
low, high = space.bounds
candidates = jnp.linspace(low[0], high[0], 131)
predictions = jax.jit(jax.vmap(lambda value: levels(value, fit_commands)))(candidates)
fitted_coefficient = candidates[jnp.argmin(jnp.mean((predictions - observed) ** 2, axis=1))]
assert space.encode(base).shape == (1,) and bool(jnp.isclose(fitted_coefficient, true_coefficient, atol=0.01))
batched_commands = jnp.array(((0.27, 0.83, 0.46, 0.71), (0.83, 0.27, 0.71, 0.46)))
batched_levels = jax.jit(jax.vmap(lambda commands: levels(fitted_coefficient, commands)))(batched_commands)
```

`Plant.parameter_space()` collects each `Fitted` value with its bounds and source. The grid fit uses
`ParameterSpace.encode` and `decode` against a short level trace, then checks recovery of the synthetic
coefficient. The batched rollout starts each command sequence from the same vessel state.

Save fitted results as physical parameter values. Import `FrozenFit` from
`process_control.sysid.frozen_fit`, then call `FrozenFit.from_vector(space, jnp.asarray([fitted_coefficient]))`,
save it with `save(Path(...))`, and later restore it with `FrozenFit.load(Path(...))`. Apply it to `base` with
`loaded.apply(space, base)` or pass it to `BoundModelBuild(..., frozen_fit=loaded)`. The fit records ordered
names, paths and units; it does not store optimizer normalization scales. A wider search bound or changed
scale therefore keeps the same fit identity, while a changed path or unit requires a new fit.

`from_vector` takes decoded physical values, not normalized optimizer coordinates. `BoundModelBuild` applies
the frozen values to its parameter vector and can use that vector for `initial_state` or compilation.
`BoundModel.default_params()` refuses to return unresolved `Fitted` initial guesses; use
`default_params(allow_unfitted=True)` only when intentionally starting from those guesses. Models without
`Fitted` values keep the ordinary `default_params()` behavior.

`Plant.bind` checks a single-valued measurement reference against the declared measurement unit and converts compatible readings at that boundary. `StateReference` requires an explicit unit for state paths without a schema; `VariableHoldup` derives `volume_m3` as `m3` and identity-chart amount coordinates from the component basis. `ScaleReference` always names its output unit. `IntervalIntegral` derives its amount unit from the referenced ledger rate. A `TupleReference` gives a sensor instrument multiple inputs, so that instrument defines the scalar reading unit.

### Commanded throttled draw

The `outflow` draw uses `ThrottledDraw`, a valve or pump set by the command `u_outflow` once per interval.
Its `ThrottledDrawParams` has three fields:

- `coefficient` (`k`, dimensionless): the fraction of rated flow passed at full opening and reference head. It is
  a `Fitted` value in the example.
- `rated_flow_m3_per_s` (`Q_r`, m³/s): the flow limit.
- `reference_head_m` (`h_r`, m): the head at which the coefficient applies.

Each interval the flow in m³/s is `Q = Q_r × clip(k × x × sqrt(max(h, 0) / h_r), 0, 1)`. Here `x` is the command
and `h` is the boundary head above the draw, in m. The clip caps the result at the rated flow and keeps it at zero
or above. Command 0 closes the valve, so the flow is zero. Command 1 is full opening, so the flow is
`Q_r × clip(k × sqrt(h / h_r), 0, 1)`.

## Sensor lag on a level measurement

A `Measurement` reads the plant through an instrument. The default `PassthroughInstrument` reports the true value.
`ResponseAnalyzerInstrument` adds a first-order lag, configured by `ResponseAnalyzerParams`. Its `t90` field is the
time in hours to reach 90 % of a step. The `Fitted` value of `t90` becomes a parameter coordinate named
`lagged_level.t90`, so `plant.parameter_space()` lists it beside the outflow coefficient.

The block repeats the vessel from the first example and adds a lagged level beside the passthrough level.

```python
import jax
import jax.numpy as jnp
import process_control as pc
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.instrumentation import ResponseAnalyzerInstrument, ResponseAnalyzerParams
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, ThrottledDraw, ThrottledDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

schema = ComponentSchema(("marker",), (False,), (0.0,), (ComponentBasis("g/m3", Quantity.PROXY, "marker"),))
area_m2 = 0.42
tank = VariableHoldup(
    schema, inlets=("inlet",), draws=("outflow",), held_draw_laws={"outflow": ThrottledDraw()},
    context=PrescribedContext(pressure_pa=101325.0),
)
draw = ThrottledDrawParams(
    pc.Fitted(0.38, (0.1, 1.4), unit="dimensionless", source="synthetic level trace"), 0.009, 2.5,
)
params = HoldupParams(0.0, PrismaticGeometry(area_m2), draw_law_params={"outflow": draw})
feed = pc.Equipment("Feed", FeedSource(schema, 293.15, 101325.0), None, finite_only_policy(), {
    "flow": pc.Setting(0.0, "m3/h"), "components": pc.Setting(1.0, "g/m3"),
})
equipment = pc.Equipment(
    "Vessel", tank, params, holdup_policy(tank),
    {"u_outflow": pc.Action("u_outflow", "dimensionless", 0.0, 1.0), "temperature_k": pc.Setting(293.15, "K")},
)
level = pc.ScaleReference(pc.StateReference("Vessel", None, ("volume_m3",)), 1 / area_m2, "m")
plant = pc.Plant(
    (feed, equipment),
    (pc.Transfer(pc.EquipmentPort("Feed", "out"), pc.EquipmentPort("Vessel", "inlet")),), {},
    {"outflow": pc.EquipmentPort("Vessel", "outflow")},
    (
        pc.Measurement("level", level, "m", 0.0, 8.0),
        pc.Measurement(
            "lagged_level", level, "m", 0.0, 8.0, instrument=ResponseAnalyzerInstrument(),
            params=ResponseAnalyzerParams(
                t90=pc.Fitted(0.01, (0.001, 0.1), unit="h", source="synthetic step test"),
                low=0.0, high=8.0, noise_std=0.0, drift_std_per_sqrt_h=0.0,
            ),
        ),
    ),
)
def initial_state(_params, _inlets):
    return {"Vessel": tank.initial_state(area_m2 * 3.0, jnp.zeros((1,)))}

model = plant.bind((4.0, "s"), 8, initial_state)
base = model.default_params(allow_unfitted=True)
space = plant.parameter_space()
state, sensors, _ = model.init(jax.random.key(0), base, {})
_, values, _ = model.step(state, {"u_outflow": jnp.asarray(1.0)}, {}, jax.random.key(1), base)
assert float(values["level"]) < float(values["lagged_level"]) < float(sensors["level"])

build = pc.BoundModelBuild(model, space, {})
params_vector = build.parameter_vector()
lag = space.names.index("lagged_level.t90")
delayed = pc.ParameterVector(params_vector.values.at[lag].set(0.02), params_vector.coordinates)
report = pc.run_acceptance(pc.AcceptanceConfig(
    build=build, params=params_vector,
    initial={"Vessel.volume_m3": jnp.asarray(area_m2 * 3.0), "Vessel.amount_coordinates": jnp.zeros((1,))},
    actions={"u_outflow": jnp.full((8,), 1.0)}, exogenous={}, key=jax.random.key(0),
    delay=pc.DelayInput(
        delayed=delayed, sensor_paths=[params_vector.coordinates[lag].path], measurement_sensors=["lagged_level"],
    ),
))
print(report.to_markdown())
```

After a draw step, the lagged reading stays between the passthrough reading and the previous level, as the
assertion shows. The acceptance sensor-delay gate (G6) varies the lag through `DelayInput`. Its `sensor_paths`
takes the coordinate's `path`, here `.instruments['lagged_level'].t90`. `BoundModelBuild` provides the parameter
vector for a `Plant.bind` model, and `delayed` changes only that value. The example configures G6 alone, so the
other gates stay unavailable.

## Free gravity drain

Use `draw_laws` with `OrificeDraw` for an uncommanded orifice or gravity drain, because it follows the stage
head continuously inside each control interval. Use `held_draw_laws` with `ThrottledDraw` for a commanded valve
or pump flow that is set once per interval; a held law needs a `u_<draw>` command and does not respond to the
head within the interval.

```python
import jax
import jax.numpy as jnp
import process_control as pc
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import HoldupParams, OrificeDraw, OrificeDrawParams, VariableHoldup, holdup_policy
from process_control.units.hydraulics import PrismaticGeometry

drain_schema = ComponentSchema(("marker",), (False,), (0.0,), (ComponentBasis("g/m3", Quantity.PROXY, "marker"),))
drain_area_m2 = 0.42
drain_tank = VariableHoldup(
    drain_schema, inlets=("inlet",), draws=("outflow",), draw_laws={"outflow": OrificeDraw()},
    context=PrescribedContext(pressure_pa=101325.0),
)
drain_params = HoldupParams(
    0.0, PrismaticGeometry(drain_area_m2),
    draw_law_params={"outflow": OrificeDrawParams(
        pc.Fitted(0.7, (0.25, 1.2), unit="dimensionless", source="synthetic level trace"), 0.02,
    )},
)
drain_feed = pc.Equipment("Feed", FeedSource(drain_schema, 293.15, 101325.0), None, finite_only_policy(), {
    "flow": pc.Setting(0.0, "m3/h"), "components": pc.Setting(1.0, "g/m3"),
})
drain_equipment = pc.Equipment(
    "Vessel", drain_tank, drain_params, holdup_policy(drain_tank), {"temperature_k": pc.Setting(293.15, "K")},
)
drain_plant = pc.Plant(
    (drain_feed, drain_equipment),
    (pc.Transfer(pc.EquipmentPort("Feed", "out"), pc.EquipmentPort("Vessel", "inlet")),), {},
    {"outflow": pc.EquipmentPort("Vessel", "outflow")},
    (pc.Measurement(
        "level", pc.ScaleReference(pc.StateReference("Vessel", None, ("volume_m3",)), 1 / drain_area_m2, "m"), "m", 0.0, 8.0,
    ),),
)
def drain_initial_state(_params, _inlets):
    return {"Vessel": drain_tank.initial_state(drain_area_m2 * 3.0, jnp.zeros((1,)))}

drain_model = drain_plant.bind((4.0, "s"), 8, drain_initial_state)
drain_base = drain_model.default_params(allow_unfitted=True)
drain_state, drain_sensors, _ = drain_model.init(jax.random.key(0), drain_base, {})
_, drain_values, _ = drain_model.step(drain_state, {}, {}, jax.random.key(1), drain_base)
assert float(drain_values["level"]) < float(drain_sensors["level"])
```

The block needs no `u_outflow` action: the orifice draw reads the vessel head at every integration step, and the
zero feed lets the level fall.

## Recycle through two vessels

This neutral example recycles liquid from one vessel to another at each interval start. The receiving
vessel has a capacity spill, and both vessels carry a conservative tracer. `BoundModelBuild` derives the
inventory scopes and transfer routes from accepted ledgers; the conservation gate reports closure for
each scope. Only G4 is configured here, so other acceptance gates remain unavailable.

```python
import jax
import jax.numpy as jnp
import process_control as pc
from process_control.components import ComponentBasis, ComponentSchema, Quantity
from process_control.fields import PrescribedContext
from process_control.integration_policy import finite_only_policy
from process_control.inventory import HoldupState
from process_control.units.feed_source import FeedSource
from process_control.units.holdup import (
    HoldupParams, OverflowLaw, ThrottledDraw, ThrottledDrawParams, VariableHoldup, holdup_policy,
)
from process_control.units.hydraulics import PrismaticGeometry

AREA_M2 = 3.6
MINUTE = 60.0
SCHEMA = ComponentSchema(
    ("tracer",), (False,), (0.0,), (ComponentBasis("kg/m3", Quantity.SPECIES, "conservative tracer"),),
)
def vessel(inlets, draws, *, recycle=False, overflow=False):
    return VariableHoldup(
        SCHEMA, inlets=inlets, draws=draws,
        held_draw_laws={"return": ThrottledDraw()} if recycle else {},
        overflow="spill" if overflow else None,
        overflow_law=OverflowLaw.CAPACITY if overflow else OverflowLaw.WEIR,
        context=PrescribedContext(pressure_pa=101325.0),
    )

vessel_north = vessel(("transfer",), ("return",), recycle=True, overflow=True)
vessel_south = vessel(("fresh", "return"), ("transfer", "product"))
recycle_params = ThrottledDrawParams(
    pc.Fitted(0.43, (0.0, 1.5), unit="dimensionless", source="synthetic recycle record"),
    rated_flow_m3_per_s=0.0093, reference_head_m=3.4,
)
params_north = HoldupParams(
    0.0, PrismaticGeometry(AREA_M2), capacity_m3=22.1, draw_law_params={"return": recycle_params},
)
params_south = HoldupParams(0.0, PrismaticGeometry(AREA_M2))
equipment = (
    pc.Equipment("Feed", FeedSource(SCHEMA, 293.15, 101325.0), None, finite_only_policy(), {
        "flow": pc.Exogenous("fresh", "m3/h", 0.0, 84.0),
        "components": pc.Exogenous("feed", "kg/m3", 0.0, 2.0),
    }),
    pc.Equipment("North", vessel_north, params_north, holdup_policy(vessel_north), {
        "u_return": pc.Action("u_return", "dimensionless", 0.0, 1.5),
        "temperature_k": pc.Setting(293.15, "K"),
    }),
    pc.Equipment("South", vessel_south, params_south, holdup_policy(vessel_south), {
        "q_transfer": pc.Setting(54.0, "m3/h"),
        "q_product": pc.Setting(21.6, "m3/h"),
        "temperature_k": pc.Setting(293.15, "K"),
    }),
)
plant = pc.Plant(
    equipment,
    (
        pc.Transfer(pc.EquipmentPort("Feed", "out"), pc.EquipmentPort("South", "fresh")),
        pc.Transfer(pc.EquipmentPort("South", "transfer"), pc.EquipmentPort("North", "transfer")),
        pc.Transfer(
            pc.EquipmentPort("North", "return"), pc.EquipmentPort("South", "return"),
            pc.TransferTiming.INTERVAL_START,
        ),
    ),
    {},
    {"product": pc.EquipmentPort("South", "product"), "spill": pc.EquipmentPort("North", "spill")},
    (
        pc.Measurement("level_north", pc.ScaleReference(pc.StateReference("North", None, ("volume_m3",)), 1 / AREA_M2, "m"), "m", 0.0, 8.0),
        pc.Measurement("level_south", pc.ScaleReference(pc.StateReference("South", None, ("volume_m3",)), 1 / AREA_M2, "m"), "m", 0.0, 8.0),
    ),
)
def initial_state(params, inlets) -> dict[str, HoldupState]:
    del params, inlets
    return {"North": HoldupState(jnp.asarray(21.8), jnp.asarray((36.8,))),
            "South": HoldupState(jnp.asarray(9.1), jnp.asarray((2.275,)))}

model = plant.bind((MINUTE, "s"), 8, initial_state)
build = pc.BoundModelBuild(
    model, plant.parameter_space(), {"fresh": jnp.asarray(0.0), "feed": jnp.asarray(0.0)},
)
params = build.parameter_vector()
initial = {
    "North.volume_m3": jnp.asarray(21.8), "North.amount_coordinates": jnp.asarray((36.8,)),
    "South.volume_m3": jnp.asarray(9.1), "South.amount_coordinates": jnp.asarray((2.275,)),
}
report = pc.run_acceptance(pc.AcceptanceConfig(
    build=build, params=params, initial=initial,
    actions={"u_return": jnp.asarray((0.77, 0.77))},
    exogenous={"fresh": jnp.asarray((84.0, 84.0)), "feed": jnp.asarray((1.7, 1.7))},
    key=jax.random.key(0),
    closure=pc.ClosureInput(build.closure_scopes, {"water": 1e-4, "tracer": 1e-4}),
))
print(report.to_markdown())
```

## Historian replay and fidelity notes

The historian extra is installed with `uv run --extra historian python path/to/your_script.py` (or
`python -m pip install 'process-control[historian]'`). `load_historian` keeps point readings at their
timestamps; replay interval i uses the exogenous row at boundary i and predicts its sensor at the next
boundary. Rule 1 aligns that prediction to recorded row i + 1 and drops the unmatched last prediction.
For bucket-averaged sensor data, use `SamplingKind.BUCKET`; Rule 1 compares the bucket mean to the
composite trapezoid over nominal-substep readings. The initial model sensor reading supplies the first
interval's start. The method and substep count are recorded in the fidelity result. Set Rule 1 limits
from the acceptance basis agreed for the plant.

The generic inventory balance is documented by the `CITATION_EXCEPTION` in `process_control.units.holdup`.
The spill and draw diagnostics record integrated amounts in m³. A mid-interval overflow or pump
interlock changes the delivered volume. Use the accepted integral even when the endpoint rate looks
plausible. Balance tolerances should reflect single-precision rounding at the scale of the tank.

Use normalized RMSE to rank calibration candidates. For multiple sensors, stack normalized errors and
matching masks as columns. The score sums the per-sensor RMSEs. Any failed replay step, missing sensor
coverage across the entire window, or nonfinite scored error yields NaN. Cross-entropy search excludes
those candidates from elite updates. A finite score still requires a separate acceptance check.

`Rule 1: PASS` means every compared sensor block has valid measured rows within its predeclared limits;
`FAIL` means at least one block has no valid rows or exceeds a limit. A failed row means the model did
not commit a valid step: it held the last good state, produced an invalid sensor, or received invalid
exogenous input. Overflow itself is expected plant behavior and does not count as a failed row. Inspect
`replay.arrays.status.reason`, `event_index`, `retries`, `completed_time_h`, `plant_valid`,
`sensors_valid`, and `exogenous_valid` to find the cause. Nonfinite exogenous rows are invalid and safely
substituted. Finite rows outside their declared plausibility bounds remain valid and appear as
`exogenous_in_range=False`; they do not hold the plant state. Use that diagnostic to review the declared
input envelope separately from model validity.

In a separate 96 m², 3.6 m overflow reproduction, same-row comparison peaked at 0.5396 m. Aligning
point samples to the next boundary while leaving the recorded balance clipped at zero still left a
0.5 m error because the bound model enforces the declared 0.5 m minimum level. Clipping the explicit-
Euler balance to both the minimum operating volume and overflow capacity, then aligning point samples,
reduced the maximum error to 3.8 × 10⁻⁶ m with zero replay failures. The historian interval is in
seconds and the model period is converted to hours, so this reproduction had no seconds-to-hours slip.

`Rule1Tolerance(signal, absolute, relative)` allows an error of `absolute + relative × |recorded|` in
the signal's units. Choose an agreed instrument accuracy or commissioning limit before comparing real
measurements. `TagBinding` maps historian columns to interface signals. Mark a tag as point-sampled
unless source documentation says the value is an average over its row's half-open time bucket. Declared
exogenous bounds validate historian values during replay; out-of-bound rows are marked invalid.

For a bucket-mean sensor, use `sampling_kind=SamplingKind.BUCKET`. Replay captures sensor readings at
nominal substep boundaries and Rule 1 applies the composite trapezoid. The replay's initial sensor
reading supplies the start for row zero. `BlockCheckResult.averaging_method` records the method and
substep count. If the replay has no initial sensor reading, row zero is masked. Record the choice and
its linear-signal assumption with the archived provenance.

For real work, use historian data, cite each datasheet value, set Rule 1 tolerances from the acceptance
basis before replay, and record the actual core revision. Provenance should include the data hash,
installed package versions, supplied revision, and named decisions; attach it to the archived fidelity
artifact. `capacity_m3` is overflow level × tank area; maximum level only bounds the sensor span.
`LevelSensorParams` uses response time `t90`, reporting limits `low` and `high`, and `noise_std`. The
`initial_modes` keys name the holdup's overflow and draw-interlock states. `substeps` is the number of
internal integration steps within each control period.

## Forecasting from history

`process_control.estimation.forecast.forecast_from_history` replays a historian trace through a bound model,
then continues the same model state open loop over future exogenous inputs and actions. It returns the
future sensors as a `(rows, sensors)` array, `bias=None` without correction, and the corrected forecast.
Future inputs are used as given; replay clips apply only to the history.

```python
forecast = forecast_from_history(
    model, params, key, history, future_exogenous, future_actions, bias_window=60
)
forecast.corrected
```

Set `bias_window` to use the mean recorded-minus-predicted gap over the last that many history rows; the gap
is aligned as the replay aligns point and bucket samples. Use the correction when the model reproduces the
dynamics but a measured datum sits at a constant offset from it. The correction removes only that per-sensor
offset, so it cannot repair wrong dynamics. If the uncorrected replay already diverges from the history,
fix the model before forecasting. Pass `bias_window=None` to forecast without correction.

For building a model of an operating plant from its documents and historian, see
[modelling-real-plants.md](modelling-real-plants.md). For diagnosing dynamics errors against plant data, see
[diagnosing-dynamics.md](diagnosing-dynamics.md).
