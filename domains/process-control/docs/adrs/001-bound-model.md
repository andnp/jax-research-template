# ADR 001: Bound process-control model

## Status

Accepted

## Decision

`Plant.bind(control_period, substeps, initial_state, initial_modes, integrator, budget) -> BoundModel` creates a fixed-topology, pure-JAX model. `control_period` is the control tick and one `Model.step` is exactly one such interval; it is independent of the agent's decision period. Plant declarations compile into the model's private instrument records; it exposes declared measurements and an opaque handle, while units, streams, and named inspection remain the white-box modelling surface. A call to `step(handle, action, exogenous, key, params)` returns `(handle, measurements, status)`. It performs one integrated plant-and-actuator advance for this interval, allowing the solver to take its fixed nominal substeps and any guarded event segments. Supplied inlet streams and exogenous signals are held constant; continuous actuator outputs vary with the integrated actuator state.

**Amendment (2026-12-19):** the original `bind(flowsheet, instrumentation, interface, ...)` entry point and its `ActionSpec`/`ExogenousSpec`/`SensorSpec` declarations record the M2 decision. Slice 3 replaces that public path with `Plant.bind`.

The bound model, `Params`, `Handle`, `StepStatus`, and `inspect` live in `process_control.model`. Authors declare `Action`, `Exogenous`, `Setting`, and `PIDLoop` in equipment port mappings and `Measurement` on the `Plant`; `Plant.bind` compiles these declarations into kernel-private records. There is no public `Instrumentation` layer. (Amendment, 2026-12-19; this supersedes the M2 module ownership recorded above.)

### Control-period order

One interval advances the plant from its current sensor/control state to the next sensor observation:

1. The caller supplies this interval's named exogenous values. The benchmark or caller generates disturbances and historian samples outside the model; when an agent decision spans multiple intervals it scans `Model.step` and supplies each interval's exogenous sample.
2. Controllers update once using the sensor readings stored in `Handle` (the preceding step's end sample, or `init`'s sample) and this interval's action/setpoint values. Actions are already decided by the caller and are not latched by the model.
3. Continuous actuator state joins the plant state for the interval advance. Controller commands are held constant as actuator setpoints. Actuator outputs are read from the evolving state at every solver stage and routed into the flowsheet. For a ramp-limited actuator, the known completion time `(target - output) / signed_rate` schedules an exact interval split that switches its derivative from the signed ramp rate to zero. Other physical crossings remain located events; coincident timed and located events use the registry tie tolerance. Start and stop rules that jump between off and running states apply at the interval start only. Continuous lagged actuators follow their lag equations during the advance. Discrete transport-delay actuators remain outside this continuous state contract.
4. The model maps supplied exogenous streams/signals and stage-time actuator outputs into the flowsheet call and invokes the integrated advance once for the full interval. The integrator performs its configured substeps internally and retains its event, projection, guard, context, and ledger semantics. Delivered flow rates contribute to the interval ledger quadratures, so the recorded total is the time integral of the routed rate over accepted segments.
5. After a successful advance, sensors sample the new plant state. Due instruments advance their sensor dynamics and sample clocks; a slower analyzer not due retains its previous reading. These end-of-interval readings are returned as the next observation and stored in `Handle` for the next controller update.
6. On a held status, the model returns the previous finite sensors and current handle state.

For interior intervals, this is observationally the same as BSM1's sensor-before-control ordering: the end sample of interval `k` is the reading the controller consumes at the start of interval `k+1`. It also matches the equalization benchmark's update order, which advances the tank before sampling its level. BSM1's `intervals_per_step` is an outer benchmark decision cadence: the benchmark latches one agent action, scans the model once per control interval, then aggregates interval sensor records. `steps_until_decision` and held open-action values therefore belong to benchmark-side action encoding in M3. Controllers and sensors update at their scheduled interval boundaries; the solver integrates actuator state derivatives but does not run controller or sensor updates at each ODE stage.

### Timed ramp completion amendment (2026-12-18)

A ramp's target time is known from its current output, clipped command, and ramp rate, so the integrator splits at that per-lane duration instead of bisecting full plant trials for the ramp surface. The event remains in the fixed registry and consumes the same transition accounting. A timed split keeps its differentiable duration on the replay tape; other located surfaces retain the implicit event-time derivative. If a located surface falls within the existing event tie tolerance of the scheduled boundary, both transitions fire together.

### M2 declared interface and mappings (historical; superseded 2026-12-19)

`ActionSpec`, signal-valued `ExogenousSpec`, and `SensorSpec` are immutable declarations with `name`, `shape`, `unit`, `low`, and `high`, plus a required `target` for actions and exogenous inputs and a required `source` for sensors. Scalar values use shape `()`. Names are unique within each category; the interface is named and mapping-based, not a positional flattened vector. The benchmark adapter may encode those named values as a vector. A stream-valued exogenous declaration is one `ExogenousSpec` per external stream, with a `fields` mapping from `flow`, `components`, `temperature_k`, and `pressure_pa` to field declarations containing shape, units, low, and high. Its runtime value is a mapping with exactly those fields; the model constructs the schema- and phase-tagged `Stream` from it. For a liquid stream, `flow` is scalar in m³/h and `components` has shape `(n_components,)` with each unit taken from the component schema; temperature and pressure are scalar in K and Pa. Gas flow and component units follow the stream contract (mol/h and mol/mol). Field bounds apply elementwise and may be scalar-broadcast or have the field's declared shape; component-field bounds follow the same component ordering as the static schema. A signal-valued exogenous spec maps one named array directly to one flowsheet input signal.

The bound object exposes `specs` (the ordered action, exogenous, and sensor declarations), `default_params() -> Params`, `init(key, params, exogenous) -> (Handle, Sensors, StepStatus)`, `step(handle, action, exogenous, key, params, *, capture_substeps=False) -> (Handle, Sensors, StepStatus)`, and `inspect(handle)`. `init` uses the same declared exogenous mapping and instrument initialization as `step`, returns the initial finite sensor readings, and reports initialization validity in `StepStatus`. All values crossing this boundary are named mappings of arrays, including empty mappings when a category has no entries.

- An exogenous binding targets exactly one flowsheet external inlet stream, with the complete per-field mapping above, or one declared flowsheet input signal. A stream binding supplies a complete schema-compatible stream rather than an unlabelled array.
- An action binding targets one instrumentation setpoint or one actuator command. Actions reach the plant through controllers or actuators; they do not write flowsheet signals directly.
- A sensor binding targets one named instrument reading. Internal streams and unit states are not implicitly observations.
- Specs declare physical shape, units, and legal limits. `bind` verifies names, route targets, stream schema, shape, and unit compatibility before tracing. A bad declaration raises a build-time `ValueError` naming the unresolved name or incompatible field and the required correction. Runtime values are arrays; traced failures are represented in status rather than Python exceptions.

`low`/`high` on interface specs describe consumer-facing legal bounds, elementwise for arrays. Any parameterized equipment or instrument limits remain traced `Params` leaves; the static spec is not a second mutable source of physical truth. Action clipping and actuator saturation are explicit instrumentation behavior and can be inspected, while exogenous values retain their physical stream/signal meaning. Exogenous spec bounds are validity bounds: a non-finite or out-of-bound value holds the step and sets `StepStatus.exogenous_valid` false (see ADR 002).

### Parameters and static structure

`Params` is one registered JAX pytree with two named mappings: `nodes: dict[str, NodeParams]` maps each flowsheet node name to that node's registered numerical parameter pytree, and `instruments: dict[str, InstrumentParams]` maps each instrument name to its registered numerical parameter pytree. These contain every numerical value that benchmarks, system identification, or randomization may vary: unit/equipment parameters, controller gains and bounds, actuator calibration/dynamics, sensor calibration/noise/range, and other numeric plant constants. Mapping keys, pytree structure, leaf shapes, and dtypes stay fixed for a bound model. `default_params()` supplies the complete tree. A value that affects array shapes, unit/module topology, event declarations, instrument order, or compiled Python structure is static binding metadata, not a traced parameter.

Current `Node.params` values are captured in the immutable `Flowsheet` graph. The bound model's single internal parameterization mechanism maps `Params.nodes[name]` to each static node template using `dataclasses.replace(node, params=...)`, then `dataclasses.replace(flowsheet, nodes=...)`. It passes that graph view through the existing `Flowsheet.advance`; the node, route, source, group, plan, and ledger objects are reused, and `build_flowsheet` is not called. This makes the node parameter arrays traced inputs without making their values JIT cache keys. The public `Flowsheet` API does not change. Instrument parameters come from `Params.instruments` through the same bound step. Adding a mutable constant requires adding it to the relevant registered parameter pytree and this single binding map. `step` receives `params` explicitly, so `run_randomization`-style code can compute and supply a new pytree each interval without the model importing or knowing about drift, randomization, or scenario policy.

### Handle, inspection, and status

`Handle` is a registered pytree with private-by-contract fields for the current accepted flowsheet state, `IntegrationContext`, sensor sample clocks/readings, actuator states, controller state, and a control-interval counter. A failed interval selects the current state as the held state; no duplicate last-good copy is stored. It does not contain agent-decision counters or held open-action values. Consumers may save/restore it, copy it with tree operations, batch it with `vmap`, and branch by passing the same handle to multiple pure calls. They must not depend on field names or access internal state through the model API; the only supported named access is `inspect(handle)`.

`inspect` returns a mapping from stable dotted paths to `InspectionValue(value, unit)`, where `value` is an array or named pytree and `unit` is a unit string or `None` when no unit is declared. Paths cover flowsheet node states, resolved external/internal streams, instrumentation state and readings, controllers, and integration context/modes. This keeps internals available for modelling, debugging, and state-estimation initialization without adding them to the normal sensor output.

`StepStatus` carries the integration status code (`SUCCESS`, `INVALID_INITIAL_STATE`, `INVALID_STAGE`, `RETRY_EXHAUSTED`, `EVENT_LOCATION_FAILED`, or `EVENT_BUDGET_EXHAUSTED`), first failed check/reason, completed time, retry count, accepted segment count, event-location iterations, mode transitions, plant, sensor, and exogenous validity flags, per-action `action_clipped` flags, and `held_last_good`. `SUCCESS` with valid finite sensors commits the full control interval and all proposed handle updates. Every non-success integration status is held at the current handle state. (2026-12-17: superseded — `DEPLETED` was removed from `AdvanceStatus`. Benchmarks are continuing tasks and `done` is always false (SPEC.md), so no status ends an episode. The former rule was:) `DEPLETED` meant the integrator located the physical wet-volume terminal event and may return an admissible partial state at that boundary; it is held because less than one full control interval completed, while sensors/controllers/actuators were scheduled for one full interval. Committing that partial plant state alongside full-interval instrument state would make the handle internally time-inconsistent. The status and `completed_time_h` expose the terminal event so a benchmark can end its episode. The counts and reason come from `AdvanceResult`/`AdvanceChecks`; `plant_valid` is true only for `SUCCESS`, and `sensors_valid` identifies a non-finite sensor sample. A non-finite sensor sample also holds the entire proposed interval even when integration status is `SUCCESS`. In all held cases the model returns previous finite sensors and preserves the current accepted physical and instrumentation state. Thus failure remains data and sensors stay finite.

`init` runs the flowsheet node policy checks and verifies that reset sensor readings are finite. It reports `INVALID_INITIAL_STATE` if either check fails. Sensor reset applies the declared measurement range, and the returned initial observations are those reset readings.

### Plant declaration ownership (amended 2026-12-19)

Plant declarations (`Measurement`, `Action`, `Exogenous`, and `PIDLoop`) compile in `Plant.bind` into kernel-private records. Runtime measurement, actuator, and controller state remains inside `Handle`. The init key seeds initial sensor and controller states. During each interval, each random sensor derives its key from the step key folded with its stable per-measurement index. The sensor carries its last boundary noise value and only the knots reached by the interval, drawing future knots from the key for the interval that reaches them; interpolation is continuous across interval boundaries without binding a future knot to an earlier key. Zero-noise traces remain unchanged. (Amendment, 2026-12-19; this replaces the M2 ownership and migration plan above.)

### Differentiation decision

The guarded integrator supports forward-mode `jax.jacfwd` and reverse-mode `jax.grad`. Its primal retains the pending-driven retry `while_loop` and records accepted segments; a custom JVP replays those segments through the shared trial functions to form tangents. Gradients are local to the selected retry, event, mode, and status path. See [ADR 002](002-reverse-mode-gradients.md) for the decision and measured costs.

`control_slots/` remains a transitional benchmark-facing composition (2026-12-17: `control_slots/` has been removed.), not the bound-model interface. M2 supplies only the generic instrumentation protocol and equalization adapters; each other plant adds its own sensor, actuator, and controller adapters with its M5 migration. Action decision latching (`steps_until_decision` and held open-action values), action-space vector encoding/decoding, normalized action handling, reward/episode logic, and benchmark-specific observation aggregation belong on the benchmark side and move to `process_control_benchmarks` in M3. A benchmark with `k` control intervals per agent decision uses `lax.scan` over `Model.step`, passes the same held action each time, supplies interval exogenous inputs, and aggregates the returned sensors itself. Only instrument-owned sample periods (for example a five-minute analyzer sampled during one-minute control intervals) are held inside instrumentation. Benchmark step functions stop duplicating sensor, controller, actuator, and plant advancement as each plant migrates; they retain scenario generation, constants/provenance, and reward/episode behavior. The existing benchmarks are not migrated in M2.

### Equalization tank worked example

The first bound model uses the existing `VariableHoldup`; it does not add a tank inventory unit. Build it with `OverflowLaw.CAPACITY`, an `IdentityChart`, one `outlet` draw interlocked at the minimum wet volume, and `HoldupParams` whose `v_min_m3` and `capacity_m3` encode the tank's level bounds through its cross-sectional area. Capacity entry/release events implement the maximum level; the wet-level event shuts off the interlocked draw at the minimum. The holdup's full inventory state and well-mixed streams supply the Flowsheet state and reports.

This is not numerically identical to `units/tank.py`. That helper performs an exact discrete interval-volume allocation: it adds the whole inlet volume, caps the requested outlet against available inventory, then clips final storage to min/max and reports interval-average overflow/unmet flow. `VariableHoldup` integrates volume and transported amount inventories with the guarded ODE solver; it locates the wet-level and capacity events, shuts the draw at the wet boundary, and applies capacity overflow after reaching the cap. Thus event timing, within-interval realized draw/overflow, and RK/substep numerical error can change trace values even when the same interval action and exogenous flow are used. The bound flow sensor reads instantaneous end-of-interval flow, while the old tank reports interval-average realized flow. The identity chart also stores full component inventories rather than only level. Record those differences in the fixed-trace comparison. `units/tank.py` has been removed.

```text
feed = Equipment("Feed", FeedSource(schema, 293.15, 101325.0), None, finite_only_policy(), {
    "flow": Setting(0.0, "m3/h"), "components": Setting(1.0, "g/m3"),
})
vessel = Equipment("Vessel", tank, params, holdup_policy(tank), {
    "u_outflow": Action("u_outflow", "dimensionless", 0.0, 1.0),
    "temperature_k": Setting(293.15, "K"),
})
plant = Plant(
    (feed, vessel),
    (Transfer(EquipmentPort("Feed", "out"), EquipmentPort("Vessel", "inlet")),), {},
    {"outflow": EquipmentPort("Vessel", "outflow")},
    (Measurement("level", ScaleReference(StateReference("Vessel", None, ("volume_m3",)), 1 / area_m2, "m"),
                 "m", 0.0, 8.0),),
)
model = plant.bind((4.0, "s"), 8, initial_state)
```

**Amendment (2026-12-19):** this example replaces the M2 interface example; its `ActionSpec.target` is historical.

**Amendment (2026-12-20):** measurement references carry or derive a source unit. `Plant.bind` rejects incompatible measurement dimensions and converts compatible readings to `Measurement.unit`. State fields with no equipment state schema require an explicit unit; `VariableHoldup` volume and identity-chart amount fields derive units from their fields and component bases. `ScaleReference` requires its output unit, and `IntervalIntegral` derives an amount unit from its ledger rate.

The optional built-in level loop maps a level setpoint action through the PI controller to the same outlet-pump actuator; the direct-flow action above matches the current default `Open("outlet", ...)` drive. The current benchmark's normalized four-element observation and level-error feature belong to the benchmark adapter, not SDK `Sensors`. Its diurnal source, demand noise/drift, and scheduled disturbances are scenario code that produces the explicit inlet `Stream` value for each control interval. A fixed-trace comparison can therefore feed the same inlet/action sequence to the existing benchmark and bound model without moving reward or episode logic into the SDK.

For the H₂S scrubber (later migration only), the sump is an inventory vessel in the Flowsheet; the absorber/packed column is a continuous contactor node connected by named liquor and gas streams; reagent delivery maps a dosing setpoint/action through the metering-pump and actuator instrumentation to the sump or column injection stream; the pH/ORP/H₂S analyzers are named sensor bindings; and the existing dosing PI loops become bound controller instrumentation. Gas/liquor feed conditions and historian replay values are explicit exogenous streams/signals. M2 defines no H₂S chemistry or plant implementation.

### Rejected alternatives

- Returning the full plant state as observations is rejected because consumers must see declared sensors by default and use explicit inspection for internals.
- A flat positional action/observation vector as the SDK contract is rejected because names, physical units, and shape mismatches would be implicit.
- Updating controllers or sensors at every ODE substep is rejected because their schedules are defined at instrumentation boundaries. Continuous actuator state derivatives are integrated with the plant so routed outputs follow their physical ramp or lag during the interval; their start/stop jumps occur at interval start, and ramp-to-target changes use located events.
- Capturing all mutable numerical parameters in the static model graph is rejected because it prevents per-step randomization and gradients with respect to `Params`.
- Putting randomization or drift inside `Model` is rejected because exogenous and parameter schedules belong to the caller/scenario.
- Raising host exceptions or returning NaN sensors on a traced solver failure is rejected because failure must remain batchable status data with finite observations.
- Keeping both `control_slots` execution and bound instrumentation as live paths after migration is rejected because it duplicates control semantics and permits trace drift.
- Putting rewards, episode termination, or RL policy logic in the bound model is rejected because the model ends at sensors and status.
