# ADR 003: Standalone process-control benchmarks package

## Status

Accepted

**Amendment (2026-12-19):** benchmark plants now declare `Equipment` and a `Plant`, then call `Plant.bind`. The M2 `model.bind` and public `Instrumentation` model below are historical and superseded.

## Context

The process-control distribution currently has one import package, `process_control`. Its
`process_control.benchmarks` package combines the reusable Flowsheet SDK with twelve benchmark
implementations, the registry, and legacy environment factories. The equalization benchmark is
still implemented by `units.tank.Tank` and the shared `control_slots` evaluator (2026-12-17: `control_slots/` has been removed.). In contrast, M2
already supplied `model.bind`, a pure-JAX `Model` with explicit `Params`, an opaque `Handle`, named
sensor readings, and `StepStatus`. Current benchmarks declare `Equipment` and a `Plant`, then call
`Plant.bind`; benchmark constants, scenarios, rewards, and episode rules remain benchmark-side.

`rl_envs.process_control_bridge` currently resolves names through
`process_control.benchmarks.registry`, obtains `(reset, step)` factory functions, infers the
flattened observation and action dimensions, then adapts to `rl_components.env_protocol`. Its
legacy adapter maps the single `done` value to `terminated` and always reports `truncated=False`.
`env_config.ProcessControlConfig` selects this path by benchmark name. Moving equalization must
not strand the other eleven legacy environments while M5 migrates them individually.

## Decision

Create `process_control_benchmarks` as the second import package in the existing distribution,
under the same `src/` tree. It imports the public `process_control` SDK and the Python standard
library plus the declared JAX/NumPy dependencies; it does not import `rl_envs`, `rl_components`, or
other monorepo packages. The SDK never imports `process_control_benchmarks`. Gymnax compatibility
is structural: define the small `Environment` protocol locally and do not add a Gymnax dependency.

### Environment and state contract

Each environment exposes `default_params`, `reset(key, params)`, `step(key, state, action,
params)`, `observation_space`, and `action_space`. `reset` returns `(observation, state)` and
`step` returns `(observation, state, reward, done, info)`, matching the Gymnax calling convention. (2026-12-17: superseded — benchmarks are continuing tasks: `reset` initialises the plant, `step` never resets it, and `done` is always false (SPEC.md). Every `step` in `src/process_control_benchmarks/` returns `done = jnp.asarray(False)`.)
The spaces expose the flattened float32 observation shape and the float32 action shape and bounds;
the environment's named SDK interface remains the source for physical units and bounds before
benchmark-side flattening and normalization.

`EnvParams` is a registered pytree containing the bound model's complete `Params` tree and the
benchmark's traced numeric constants and scenario parameters. Static topology, instrument order,
reward functions, and scenario-generation structure stay in the environment closure/configuration.
`EnvState` is a registered pytree containing the opaque model `Handle`, scenario-generator state,
the control-interval time index, and the episode interval count. It does not duplicate model or
instrument state that already belongs in `Handle`. Both pytrees have fixed structure, shapes, and
dtypes for an environment instance and are usable by `jit`, `vmap`, and `lax.scan`.

The benchmark owns its decision cadence. For a decision spanning `k` model control intervals, it
latches/encodes the agent action once, scans `Model.step` exactly `k` times with that held action,
generates the corresponding exogenous sample and key at each interval, and aggregates the returned
sensors and interval rewards. `Model.step` remains one instrumentation/control interval, as fixed
by ADR 001.

The benchmark uses end-of-interval model observations. A new `Handle`, the next sensor mapping,
status, scenario state, and counters are carried through each interval. Rewards use only declared
sensors and declared economic quantities; benchmark code cannot read internal plant state through
the normal API. (2026-12-17: superseded — `AdvanceStatus` no longer has `DEPLETED`, so `StepStatus` cannot report it; the continuing-control contract in SPEC.md applies.) Formerly, if `StepStatus` reported `DEPLETED`, the benchmark declared whether that physical
event is task termination or a simulation cutoff. For equalization, reaching the minimum wet-level
interlock is a modeled mode transition: outlet flow stops, the episode continues with `SUCCESS`, and
continued outlet demand is penalized as unmet flow. Other non-success held statuses (retry/event budget
exhausted, invalid stage, invalid exogenous input, or invalid sensors) are simulator failures and
also truncate the episode; reporting them as terminations would train agents toward zero
continuation value after a numerical failure. (2026-12-17: superseded — no benchmark terminates, truncates or auto-resets; `done` is always false and no terminal-cause or terminal-observation metadata is returned, per SPEC.md. The former rules follow.) The episode transition reports `done=True` and a
terminal-cause code in `info`. The benchmark auto-resets on a terminal transition using a reset key
derived from the supplied step key, returning the reset observation and state for scan-friendly
collection. `info` retains the terminal observation, terminal model status, terminal cause, and
benchmark metrics under fixed keys, along with a `truncated` boolean. The bridge maps `done` and
`info["truncated"]` to distinct `terminated` and `truncated` fields. A time limit and equalization
held-failure cases set `done=True`, `truncated=True`; a benchmark-defined physical task
terminal may set `done=True`, `truncated=False`.

`info` is a fixed-key dictionary of array leaves, stable over reset/step tracing and batching. It
contains terminal-cause information, the model `StepStatus` fields needed for
diagnosis, and benchmark metrics such as constraint penalties. It does not contain Python objects,
variable-length collections, or hidden plant state, except explicitly named inspect-derived
evaluation diagnostics such as `true_level`; those diagnostics never enter observations or rewards.
(2026-12-17: superseded — there is no auto-reset, so no reset metadata is returned in `info`.) Auto-reset metadata is retained in `info` so the returned observation can safely be the next
episode's reset observation.

### Benchmark composition and provenance

An entry is organized into four explicit parts:

* `datasheet` declares the plant `Equipment` and `Plant`, then calls `Plant.bind`;
* `constants` supplies identified `Params` overrides and records the source of those constants;
* `scenario` generates explicit exogenous values and parameter variation, including noise, drift,
  and periodic disturbances, from the supplied PRNG keys;
* `reward` and `episode` consume observations, statuses, and declared economic quantities and
  define reward, termination, truncation, and auto-reset. (2026-12-17: superseded — termination, truncation and auto-reset are removed; `done` is always false, per SPEC.md.)

These parts configure the SDK and add no process physics. Reusable physical behavior belongs in
`process_control` units or instrumentation, not a benchmark adapter. Benchmark rewards may not
inspect `Handle` internals or introduce an undeclared plant signal as an observation. `info` may
include explicitly named inspect-derived evaluation diagnostics, but those diagnostics are excluded
from observations and rewards.

Every benchmark entry has exactly one provenance kind: `published_reference_plant`,
`identified_real_plant`, or `synthetic`. The registry record includes its stable name, environment
factory, description, provenance kind, citation (or an explicit not-applicable value), constants
source (paper/datasheet/identification diary, or an explicit synthetic-assumption record), and any
runtime requirement such as x64. Published benchmark citations identify the reference model and
trace source. Identified real plants identify the cleared identification source, without bundling
private historian data. Synthetic entries label assumptions as assumptions rather than implying
plant calibration. Provenance is declarative metadata and does not change dynamics.

Each package owns one registry: `process_control_benchmarks` lists only migrated environments,
while the legacy registry in `process_control.benchmarks` lists only unmigrated factories. The
bridge resolves a name in the new registry first and otherwise in the legacy registry. A name may
appear in exactly one registry; the bridge-boundary test enforces this while M5 proceeds. M3 adds
equalization only to the new registry and removes it from the legacy registry. The legacy package
and its entries disappear one-by-one as each plant migrates, with `process_control.benchmarks`
deleted after the final M5 migration.

### `control_slots` disposition (2026-12-17: `control_slots/` has been removed.)

The migration separates agent-facing action policy from reusable control instrumentation. The
equalization implementation stops using `control_slots` in M3. Shared legacy symbols remain only
for the eleven unmoved benchmarks until their M5 steps; they are not imported by the new package.

| Module and public symbols | M3/M5 destination | Use while M5 is in progress |
|---|---|---|
| `action_space.Action`, `ActionSpace`, `collect`, `names`, `periods`, `low`, `high`, `encode`, `decode` | Benchmark-side action declarations, normalization, and vector encoding in `process_control_benchmarks`; equalization defines its space from its interface. Remove legacy equalization-only use. | `chlorine`, `ph_neutralization`, `bsm1`, `dewatering`, `membrane_fouling`, `anaerobic_digester`, `reject_water`, `drinking_water_train`, `combined_np`, and `h2s_scrubber_drives` use these today; replace them with benchmark-side space metadata at their M5 migration. The legacy registry also uses `ActionSpace` to expose their dimensions and bounds. |
| `evaluation.Drive`, `ControlSlotsState`, `LoopRecord`, `ControlSlotsOutput`, `initial_state`, `step_controls` | Plant-side declarations compile through `Plant.bind` into kernel-private controller and actuator records; action hold/counters belong to benchmark `EnvState`. Remove the equalization-only evaluator path. | (Historical M2 target, amended 2026-12-19.) The bound SDK now compiles `Plant` declarations directly; the public `Instrumentation` / `LoopBinding` adapter layer was deleted in slice 3. |
| `evaluation.latch_open_actions` | Benchmark-side action decision latch; legacy callers keep its counters and held values in `ControlSlotsState`. M3's fixed-interval scan carries the action without storing latch fields in `EnvState`. | The same ten factories listed for `evaluation` use it today; their latch moves with their M5 migration. |
| `loop.LoopController`, `LoopResult`, `PIControllerAdapter`, `PIDControllerAdapter`, `Loop` | SDK instrumentation/controller binding and traced loop mode. M2's PI level loop is the equalization path; other plant adapters are added with their M5 migrations. The legacy declaration/adapter path is deleted per migrated benchmark, not wrapped in parallel. | `chlorine`, `bsm1`, and `h2s_scrubber` (including `h2s_scrubber_drives`) use these today; remove each legacy dependency with its M5 migration. |
| `sources.Fixed`, `Schedule`, `Open`, `Offset`, `Source`, `Setpoint`, `SourceDeclaration`, `collect_open_sources`, `evaluate_source`, `evaluate_setpoint` | Benchmark-side action encoding and benchmark scenario/setpoint construction where the value is agent-facing; reusable controller setpoints and loop modes become SDK instrumentation bindings. Delete the equalization-only imports when its old implementation is removed. | `chlorine`, `ph_neutralization`, `bsm1`, `bsm1_avn` (and its initial-state helper), `dewatering`, `membrane_fouling`, `anaerobic_digester`, `reject_water`, `drinking_water_train`, `combined_np`, and `h2s_scrubber` (including `h2s_scrubber_drives`) use these today; remove callers with each M5 migration. |
| `modulator.ModulatorKind`, `DutyCycle`, `Modulator`, `apply_modulator` | Benchmark-side scenario/action behavior. These are not part of the equalization SDK adapters and are not copied into M3's environment package. | `bsm1` and `bsm1_avn` (including its initial-state helper) use these today; migrate their behavior with those M5 benchmarks. |
| `__init__.py` | No public re-export layer; package modules remain explicit. | No compatibility facade is added. |

This is a migration boundary, not a second live path: a migrated benchmark uses the bound model and
new environment contract only. The retained legacy path is limited to benchmarks explicitly
scheduled for M5.

### `rl_envs` bridge

`rl_envs.process_control_bridge` remains the consumer-side adapter and depends on both benchmark
providers during the migration. It resolves each name in the new registry first and falls back to
the legacy registry only when that name is not migrated; duplicate names are an error. For
equalization it queries the new `Environment`'s observation/action spaces, calls its reset and step
functions, and maps the returned observation to the bridge's flat float32 observation. The
environment owns action normalization/encoding and decision cadence; the bridge only presents the
dimensions, bounds, batching-compatible state, and termination signals expected by
`rl_components.env_protocol`. For the eleven legacy names the bridge keeps their current
observation flattening, action bounds, `RunRandomization`, and done mapping.
`env_config.ProcessControlConfig` continues selecting by benchmark name; no SDK or benchmark import
points back into `rl_envs`.

Migrated benchmarks use their `EnvParams` scenario path for traced parameter draws and drift; the
bridge rejects its `RunRandomization` argument for those names. The `RunRandomization`/`randomize`
wrapper remains only for the eleven unmoved legacy factories and is deleted at the end of M5.

The bridge migration is removed only after the final benchmark moves in M5. At that point it
consumes the new package registry exclusively and the legacy adapter and registry are deleted.

### Package boundaries and tests

The package dependency direction is one-way:

```text
process_control_benchmarks -> process_control
rl_envs -> process_control_benchmarks, or the legacy process_control.benchmarks path during M5
process_control -/-> process_control_benchmarks
process_control_benchmarks -/-> rl_envs or other monorepo packages
```

Import-boundary tests inspect package imports and fail if the SDK imports the benchmark package,
or if either process-control package imports `rl_envs`, `rl_components`, or another monorepo
package. The new package's tests exercise its public environment with `jit`, `vmap`, and `lax.scan`;
bridge tests cover new-package equalization and all eleven legacy registry entries. These are
structural/contract checks, not import-time runtime guards in production code.

### Equalization migration and numeric acceptance

Equalization is synthetic. Its new benchmark builds the same equalization instrumentation and
binds the tank on `VariableHoldup` with an identity chart, capacity overflow, and an interlocked
outlet draw, using the existing M2 worked-example configuration. It does not retain a second
`units.tank.Tank` implementation in the new package. The numeric trace comparison runs seed `0` for
96 control intervals (`dt=0.25 h`, one day), with sensor noise disabled, the same fixed
deterministic exogenous trace, and the fixed outlet-flow action sequence `[0, 75, 150, 75] m³/h`
repeated 24 times. Compare every observation, reward, status, and the named
level/inlet-flow/outlet-flow sensors; report maximum absolute and relative differences per sensor
and reward. Separately run the configured noisy environment and report that each sensor's observed
noise statistics match its configured standard deviation; exact legacy noise samples are not
compared because the bound model uses keyed per-instrument draws. Acceptance is numeric reporting
plus preservation of qualitative behavior: level stays within the same physical limits, capacity
overflow and minimum interlock still occur under matching stress traces, and reward still penalizes
flow changes, deviation, level-band excursions, and constraint violations. No unsupported claim of
bitwise equality is made for this synthetic rebuild.

One known semantic difference is expected: the bound flow sensor reads instantaneous
end-of-interval flow, while the old tank reported interval-average realized flow. This is already
measured in M2 and must be stated in the trace report; do not loosen its tolerance to the pump's
full range or describe it as an unexplained numerical error. The identity chart also stores full
component inventories rather than only scalar level. M3 removes the old equalization benchmark,
its registry entry, and its callers; `units/tank.py` has been removed.

The M3 noise-free fixture records the legacy run before deleting that implementation. With the
16-substep bound model, maximum absolute/relative differences over all 96 intervals are: true
level `1.43e-5 m` / `3.15e-6`; measured level `1.38e-5 m` / `3.14e-6`; inlet flow `7.63e-6 m³/h`
/ `1.33e-7`; realized outlet, overflow, and unmet outlet flow are unchanged; reward `8.79e-3` /
`7.01e-3`. The level tolerance (`2e-5 m`) covers float32 volume accumulation across the
16-segment interval integration. The inlet-flow tolerance (`1e-5 m³/h`) covers source arithmetic
roundoff. The reward tolerance (`1e-2`) covers the intentional sensor-based level-band reward;
the legacy reward used true level. Sensor noise is disabled in this comparison. Capacity and
minimum-interlock stress traces are checked separately because their event timing has distinct
semantics. The observation maximum absolute/relative difference is `2.77e-6` / `8.01e-6`; all
96 intervals report `SUCCESS`, valid plant state, and no held step. Four model substeps produced
`EVENT_LOCATION_FAILED` at capacity, while sixteen located the event and produced overflow, so the
benchmark uses sixteen substeps to preserve that boundary behavior.

### Project migration

The direct legacy equalization config import in
`projects/process-control-baselines/process_control_baselines/qualification.py` moves to
`process_control_benchmarks.equalization_tank`. The project's `envs.py` and `rl_evaluation.py`
resolve benchmark metadata through the RL bridge because the two package registries are separate.
Its `control_slots.loop` and `control_slots.sources` imports remain for project-side chlorine
controller baselines (2026-12-17: `control_slots/` has been removed; these imports are stale.). Equalization is also selected by name in project experiments, evaluation,
baselines, qualitative/qualification helpers, and bridge tests; those names remain stable and
resolve through the new registry. Telemetry consumers use `measured_level`, `realized_outlet`, and
the inspect-derived evaluation diagnostic `true_level`; duplicate `level` and `outlet_flow` info
aliases are not part of the contract. Project consumers already use the retained names. Project
bridge tests cover the new package while the other eleven names continue using their legacy
implementations.

The M3 core implementation and project migration are one coordinated step in the monorepo: prepare
the project source changes against the new package and report their diff with the core commit range.
The monorepo owner performs the core pointer bump and commits it together with the project migration,
so every `main` revision has a working project. The core milestone does not commit the monorepo
pointer itself.

## Consequences

The standalone benchmark package makes benchmark environments usable without coupling the generic
SDK to RL conventions. Equalization provides the first end-to-end consumer of the M2 bound model;
its noise-free trace comparison exposes semantic differences while its noisy run checks the new
keyed sensor-noise contract. The bridge resolves one package registry at a time, preserving the
eleven unmigrated benchmarks until M5 without placing legacy entries in the new package. The
package adds a second import namespace and environment contract; the old registry and
`control_slots` evaluator are removed as their final callers migrate (2026-12-17: `control_slots/` has been removed.).
