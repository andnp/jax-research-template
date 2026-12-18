# process-control — product specification

| Field | Value |
|---|---|
| Status | Accepted baseline with proposed extensions below |
| Owner | Andy |
| Created | 2026-12-11 |
| Related | [2026-05-16 modelling toolkit design](../../docs/design/2026-05-16-process-control-modeling-toolkit.md) (this spec supersedes it where they conflict) |

## Vision

A process-modelling SDK that builds simulators of real plants from published unit models and the plant's
historian data. Each simulator is as faithful as first principles and the historian allow, carries honest
uncertainty, and is RL-ready, without deciding how RL uses it.

The SDK is generic. It is not a fixed list of benchmark problems: benchmarks and plant models are configurations
built with it. Published RL benchmarks live in a separate benchmarks package in this library (see Benchmarks);
every other plant model lives in project code.

## Users

| User | Job to be done |
|---|---|
| Benchmark author (researcher) | Build a credible, challenging simulator for an RL benchmark and state what it supports. |
| Modelling agent (unreviewed) | Turn a new plant's flowsheet, tag list and historian into a calibrated model with a fidelity report, using only SDK tools. Plants span industries: water and wastewater, oil and gas, pulp and paper, mining. |
| Consumer (RL controller, benchmark suite) | Use the model however it chooses: decision-time planning (MPC-style), data augmentation (Dyna-style), learned world models trained end to end (Dreamer-style), or anything else. |

## Expectations

Models are as good as first principles and historian data can make them, and no better. Because an LLM will
build them and no one will review its output, consumers must assume every model is misspecified:

- For benchmarks: directionally right and challenging.
- For real plants: a prior to learn from, not a model to run MPC on and call it done.

## Capabilities

1. **A unit library with citations.** Each module declares its ports, parameters (units, priors, valid range) and
   the published paper or artifact it implements. The well-researched modules (chemistry, contactors, tanks, pumps,
   analyzers, standard loops) are plug-and-play across industries.
2. **Flowsheet assembly.** Connect modules into a plant and compile it to a batched JAX simulator. Conservation
   and units are checked when the flowsheet is built. Solver failures are reported as data, never as silent NaNs.
3. **Bulk historian loading from polars.** Polars DataFrames are the only way historical data enters the SDK:
   tag mapping, gaps, shutdowns and operating modes, turned into JAX arrays. Connectors and loaders belong to
   project code.
4. **White-box system identification.** Learn unknown physical parameters from data: identify blocks in order,
   search parameters, score fidelity against the plant's own behaviour, and adopt through gates fixed before the
   run. Black-box models do not belong here.
5. **Uncertainty.** Each model ships with its plausible range: near-optimal parameter sets, randomization ranges
   and slow drift.
6. **State estimation.** A generic ensemble filter that tracks any model alongside its plant from the existing
   sensors only, and reports which hidden quantities the sensors cannot recover.
7. **Standard controllers.** PI and PID loops, with stop and restart logic, for the loops RL does not own. A
   plant's own loops are part of the plant as operated.
8. **An RL-ready, pure-JAX model interface.**
   - Units and internal modules show their state openly: streams and ports carry concentrations, flows and
     temperatures between units, and that is how a flowsheet communicates internally.
   - Binding a flowsheet produces a model object with its own API. The model knows its actions (setpoints and
     manipulated inputs) and its observations (sensors), and its step maps an action to the next observation.
     Sensors are its only output: internal state variables are never part of the model's default API and are
     available through explicit inspection only.
   - Model state is an opaque pytree handle the consumer can save, restore, copy and branch from without seeing
     what is inside. State estimation builds that handle from observed sensors.
   - Actions and sensors are declared with shapes, units and limits.
   - Step functions are pure: no host callbacks, Python side effects or hidden randomness. They compile under
     `jit`, `vmap` and `lax.scan`, so a model drops into an end-to-end compiled learning loop. Randomness comes
     from explicit PRNG keys; runs are deterministic given a key.
   - Gradients flow through the model where the physics allows; system identification relies on it.
   - No rewards, policies or learning.
9. **An SDK the modelling agent can drive.** Self-describing modules, errors that say what to fix, recorded
   provenance, and fidelity reports readable without the code.

## Proposed authoring and validation contract

The first product test is whether an agent can turn a P&ID, equipment records and a historian
into a reproducible testbed for screening controllers. Prioritize dynamics that could reverse a
decision. State which operating regimes the evidence supports. Site deployment requires separate evidence.

The following examples specify **target APIs**. New names are illustrative and unavailable today.
Keep the [bound model contract](docs/adrs/001-bound-model.md) and one execution path through
`build_flowsheet` and `bind`. The [roadmap](docs/roadmap.md) records the motivating trials.

### Describe equipment in engineering units

```python
tank = CylindricalTank("T101", diameter_mm=44.5, height_mm=300, initial_depth_mm=100)
pump = LinearPump("P101", gain_ml_s_per_v=3.3, command=Action("P101_V", unit="V", limits=(2, 7)))
drain = GravityOrifice("FO101", diameter_mm=4.8, cd=Fitted("cd"))
plant = Plant(connections=[(basin, pump, tank), (tank, drain, basin)])
plant.measure("LT101_V", tank.depth, mm_per_volt=61, delay_ticks=0)
model = plant.bind(period_s=2, parameters=fit.values)
```

Here `basin` is an external constant-head boundary. The voltage limits describe the study envelope.
Require a source for equipment ratings. Resolve fitted paths before compilation and convert units once.
Show required ports, quantities, direction and configuration-dependent arity before instantiation.
On invalid wiring, name both tags, the offending field and a corrective action. Allow a project-defined
pure JAX law with declared dependencies, units and evidence through the same assembly checks.

### Give every transfer one owner and one clock

```python
plant.transfer("P21", source=b, destination=a, rate=recycle_law,
               reads=(b.volume, command), timing="interval_start")
plant.transfer("product", source=b, destination=sink, rate=product_law,
               reads=(b.head,), timing="integration_stage")
```

A transfer supplies equal and opposite amounts to the connected inventories. At each integration
stage use the same realized flow for water and advected tracer. A held flow still transports the
current upstream concentration. Declare reaction sources, sinks and conserved bases separately.
Reject algebraic cycles without a state break. Identify the participating ports in the error.

T-101 drainage follows true head at each stage. R-2 samples B volume and pump command once per
minute, clips recycle to its physical limit and holds that rate. Only declared feedback can route a
sensor into actuation. Changing sensor delay in open loop must leave transfers and inventories unchanged.

### Account for accepted transfers

```python
trace = replay_testbed(model, initial, actions, disturbances, keys, params)
balances = check_conservation(trace, quantities=("water_volume", "tracer_mass"),
                              scopes=("unit", "plant"), tolerances=limits)
```

Keep `step` returning handle, sensors and status. Collect diagnostics explicitly during replay.
Reuse `LedgerSpec` and the accepted quadratures behind `IntervalIntegral`. Exclude rejected attempts.
For each interval report inventory change minus signed integrated transfers and declared sources,
including spill. Internal transfers cancel at plant scope. Give projections their own accounting.
Flag a held interval as failed even if its residual vanishes. Missing terms make a check unavailable.

Report quantity, basis, units, interval, owner, signed contributions, residual, tolerance and worst
excursion. At 11.8 m³ with a 12 m³ crest and net inflow 0.5 m³/min, one minute yields 0.3 m³ spill.
Tests must catch an omitted spill, a reversed sign and using the final rate for the whole minute.

### Validate the submitted model independently

```python
report = validate_testbed(model, cases=cases, checks=checks, provenance=record)
report.write_json(path)
```

Run the actual transition under `jit`, `vmap` and `lax.scan`. Change one pump action in one lane.
Check actuator direction, first affected observation, saturation, recovery and deterministic replay.
Verify finite states and separately count numerical failures, held steps and invalid inputs or sensors.
Force a failure to prove detection. Check delay isolation and the balances above against independent
expectations. Keep diagnostics outside default observations and render reports on the host.

For every check publish pass, fail or unavailable, reason, support, threshold and worst case.
A required unavailable check blocks qualification. Preserve input hashes, fitted values, revisions
and seeds. Link [calibration](../../docs/specs/process-control-calibration.md) evidence to the
[screening consumer](../../docs/specs/process-control-policy-screening.md). Policy evaluation stays outside the SDK.

## Benchmarks

Identified plants published as RL research benchmarks live in this library, in a separate package (for example
`src/process_control_benchmarks/`) that consumes the SDK the way its tests do. The SDK never imports it.

Each benchmark does only three things:

1. Builds its model from the plant's datasheet with SDK units and flowsheets.
2. Applies the identified constants from the system-identification and modelling work, so the model matches the
   real plant.
3. Configures noise, drift, exogenous data streams and periodic disturbances.

Together these produce a gymnax-compatible environment: pure `reset` and `step` functions with explicit
parameters and PRNG keys, and the benchmark's reward. Benchmarks are continuing tasks: `reset` initialises the
plant, `step` never resets it, and `done` is always false. A benchmark contains no new physics;
anything a benchmark needs that a second plant could reuse goes into the SDK.

## Distribution

The library (SDK, benchmarks package, tests, docs and bundled data) must stand alone: it will be copied into
another company monorepo and later open-sourced as an RL benchmark suite.

- **Self-contained folder.** Everything ships from this directory: source, tests, docs, data and packaging.
  Nothing it needs lives elsewhere in this monorepo.
- **Minimal dependencies.** The SDK and benchmarks import only JAX, NumPy and the standard library, all declared.
  Polars is an optional extra for bulk loading. Gymnax compatibility is a protocol, not a dependency.
- **No monorepo imports.** Neither package imports any other `core` or project package. Code from elsewhere that
  the library needs is moved in, not imported.
- **Open-source ready.** A licence, and redistribution rights recorded for every bundled dataset. A benchmark
  built from a private plant ships only constants and streams cleared for release, anonymised where needed.

## Out of scope

- RL and machine learning in the SDK, except white-box system identification. The benchmarks package defines its
  environments' rewards but contains no learning.
- Grey-box correction (residual networks and the like): the consumer's problem.
- Integration with particular RL frameworks and agents. Adapters live in `domains/rl/envs`, which consumes the
  benchmarks package; neither the SDK nor the benchmarks package imports it.
- Data connectors and loaders.
- Controllers beyond standard PI and PID.

## Quality bar

- **Generic.** No plant-specific code in the SDK; benchmarks are configurations of it in their own package.
- **Cited.** Every module implements a published paper or artifact. An unpublished model rule is an exception and
  must be marked as one, with its justification.
- **Well tested.** Conservation, physical limits, published reference cases, and edge cases such as zero flow.
- **Pure JAX.** Everything past bulk loading is traceable, batchable and compiled.
- **Honest.** Every model states its uncertainty and what its fidelity report supports.

## Success measures

- A new plant goes from historian data to a calibrated model with a fidelity report in days, not months.
- A new benchmark needs little or no new library code.
- A model runs inside a compiled training loop with no host round trips.

## Known limitation

- Reverse-over-reverse `jax.grad(jax.grad(loss))` is unsupported through the guarded integrator's dynamic
  `while_loop`; forward-over-reverse `jax.hessian(loss)` is supported. See ADR 002.
