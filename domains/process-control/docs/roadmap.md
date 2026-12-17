# process-control — roadmap to the SDK specification

| Field | Value |
|---|---|
| Status | Accepted |
| Created | 2026-12-11 |
| Spec | [SPEC.md](../SPEC.md) |

Milestones that take the package from its current state to [SPEC.md](../SPEC.md). Each milestone lists its
design decisions, concrete tasks and acceptance checks.

## Decisions (2026-12-11, Andy)

| Question | Decision |
|---|---|
| Exogenous data | An explicit input to every step. A model never generates its own disturbances: benchmarks supply synthetic streams, while system identification and state estimation supply historian streams. |
| Model scope | Flowsheet only. A model comes from binding a `Flowsheet`; every plant, including the H₂S scrubber, is rebuilt on one before its benchmark moves. |
| Numerics after a rebuild | (Superseded 2026-12-15, below.) Published benchmarks (BSM1, BSM1-AvN) match their published reference values within the published tolerances. H₂S passes the 015 scorecard with no Rule 2 break against r1 on the old code; otherwise the r1 response search is re-run on the rebuilt model before adoption. Synthetic benchmarks report trace differences and are accepted if their qualitative behaviour holds. |
| Benchmarks kept | All 12, each labelled by provenance: published reference plant, identified real plant, or synthetic. |
| Packaging | One distribution with two import packages under `src/`: `process_control` (SDK) and `process_control_benchmarks`. |
| H₂S exogenous data | Synthetic streams fitted to the historian's statistics ship by default; the real historian replays through the polars loader. Nothing private is bundled. |
| Project migration | A core milestone that breaks project imports is followed by a monorepo commit that bumps the core pointer and migrates the project, so the project works at every `main`. |
| Licence | Apache-2.0. |

## Decisions (2026-12-15, Andy)

The legacy code was never validated, so matching it says only that a rebuild did not break by accident. These
supersede the 2026-12-11 "Numerics after a rebuild" row.

| Question | Decision |
|---|---|
| Validation target | Ground truth, never legacy. Identified plants are judged against their historian (Rule 1), published plants against their published references, and synthetic plants on physical soundness: conservation, physical states, substep convergence, cited parameters and qualitative behaviour. Legacy parity was a migration regression check only and ends with M5. |
| H₂S adoption | r1 is adopted on the rebuilt model despite 21 Rule 2 breaks against r1; Rule 2 against r1 gates nothing. Re-identification moves to M6. |
| H₂S numerics | A first-order split: the column, absorbed load and feeds are sampled once per plant step (`Node.step_sampler`) and held through the sump integration, RK4 with 16 substeps. |
| Performance | An SDK step-performance milestone (M5b) runs after M5 and before M6, whose batched searches it makes affordable. |
| Project code | `process-control-baselines` is prototype code: each file is ported or deleted, with git history as the record. |

## Decisions (2026-12-17, Andy)

These amend the acceptance checks of M5b, M6 and M8 after the original checks proved unreachable within those
milestones. Each milestone's status entry records the evidence.

| Milestone | Amended acceptance |
|---|---|
| M5b | The remaining throughput gap is attributed by matched instruction counts, and the attribution and the changes made are recorded. The 3× gate stays a target, not a gate: the remaining gap is a fixed per-step SDK cost, and closing it means changing SDK contracts. |
| M6 | The re-identified H₂S model passes Rule 1 on its training span. Held-out span failures are recorded with diagnostics and the plant data that would resolve them, and NOT EVALUABLE checks are listed with their reasons. |
| M8 | Every published and synthetic benchmark's validation suite passes. The identified H₂S plant is judged under M6's amended acceptance in experiment 029, because its historian cannot live in this package. |

## Design: the bound model

A bound model is a plant plus its instrumentation, advanced once per control interval and exposing sensors only. The control interval is independent of the benchmark agent's decision period; a benchmark with multiple intervals per decision scans the model and aggregates sensors outside it.

```text
bind(flowsheet, instrumentation, interface, control_period) -> Model

Model
  specs: actions, exogenous, sensors        # names, shapes, units, limits
  default_params() -> Params                # every identified and randomizable constant
  init(key, params, exogenous) -> (Handle, Sensors, StepStatus)
  step(handle, action, exogenous, key, params) -> (Handle, Sensors, StepStatus)
  inspect(handle) -> named internal states  # explicit, never on the default path
```

- One `step` is one instrumentation/control interval. Controllers use the readings stored in the handle (the preceding step's end sample or the init sample), actuator dynamics advance, and the model holds that interval's exogenous streams/signals and realized manipulated values through one `Flowsheet.advance`. It then samples the new plant state and returns/stores those end-of-interval readings as the next observation; a slow instrument holds its reading until due. This is equivalent to BSM1's interior sensor-before-control order because one interval's end sample is the next interval's start reading, and matches equalization's advance-then-sample order. Agent-action decision latching and action encoding stay in the benchmark. A benchmark whose decision step spans `k` intervals scans `step` `k` times with its action held and aggregates returned sensors itself.
- `Params` is a registered pytree with `nodes: dict[node_name, NodeParams]` and `instruments: dict[instrument_name, InstrumentParams]`; keys, structure, shapes, and dtypes are fixed per bound model. The bound model maps each traced node parameter pack into a parameterized graph view with `dataclasses.replace(node, params=...)` and `dataclasses.replace(flowsheet, nodes=...)`, preserving the compiled groups/plan. It passes that view through the existing `Flowsheet.advance`; the public Flowsheet API does not change and `build_flowsheet` is not rerun.
- A stream-valued exogenous spec names one external inlet and declares a field spec for `flow`, `components`, `temperature_k`, and `pressure_pa`; the runtime value is a mapping of those fields. Each field declares shape, unit, low, and high, with bounds applied elementwise (scalar bounds may broadcast). Component units and ordering come from the stream's static schema. A signal-valued exogenous spec declares one signal array directly.
- `StepStatus` carries the integration status, failed reason, completed time, retry/segment/event counters, validity flags, and `held_last_good`. `SUCCESS` with valid finite sensors commits. Every non-success status, including `DEPLETED`, returns the previous handle and finite sensors; a non-finite sensor also holds the interval even if integration status is `SUCCESS`. `DEPLETED` is a physically located terminal event but may complete only part of the control interval, so committing the plant boundary alongside full-interval instrumentation state would be inconsistent. Its status and completed time let the benchmark end the episode.

- **Flowsheet** is the continuous plant: units, streams and the coupled ODE. It is unchanged, and units keep
  showing their state.
- **Instrumentation** is the sampled layer: actuators (pump curves, valve models), sensors (analyzer lag, noise,
  range, redundancy), and the plant's own loops (PI/PID, setpoint weighting, stop and restart, loop modes). It is
  evaluated on the control period around the flowsheet advance.
- **Interface** declares which setpoints and manipulated inputs are actions, which external inlets and signals
  are exogenous, and which instrument readings are sensors.
- **Handle** is a registered pytree whose fields are private by contract and contain the current accepted flowsheet, integration context, instrument/controller state, and control-interval counter, so consumers can save, copy, `vmap` and branch it without depending on its layout. Failed steps hold the current state without storing a duplicate. It contains no agent decision latch. Only `inspect` names its contents.
- **StepStatus** reports integration results and validity as data, including whether the full interval committed or was held. Sensors are never NaN; every non-success status holds the current state and says so.
- **Params** is the named `nodes` and `instruments` pytree of every numerical constant a benchmark, system identification or randomization may set. It is traced, so changing a value never recompiles; topology and array shapes stay static.
- `step` is pure and compiles under `jit`, `vmap` and `lax.scan`. The init key seeds initial sensor/controller state; each random instrument folds its stable index into the interval step key. Sensors carry noise knots continuously across interval boundaries and draw only new knots from the step key. Zero-noise traces stay unchanged.

## Design: a benchmark

```text
process_control_benchmarks.<name>
  datasheet: the plant's equipment and layout  -> Flowsheet + Instrumentation via SDK units
  constants: identified Params overrides       (from system identification, cited to its diary)
  scenario:  noise, drift, exogenous generators, periodic disturbances
  reward and episode structure
  -> Environment (gymnax-compatible)
```

The environment matches gymnax's interface without depending on it: `default_params`, `reset(key, params)`,
`step(key, state, action, params)`, `observation_space` and `action_space`. A benchmark adds no physics. Rewards
use only sensors and declared economic quantities.

## Milestones

Milestones run in order on core `main`; M0 runs in parallel in the project.

### M0 — H₂S upkeep (project)

1. Re-centre the domain-randomization table on r1, using the response search's near-optimal spread, and add an
   inlet-CO₂ draw.
2. Diagnose randomized draw 14's integration failures on the held-out winter; fix in the library if it is a solver
   defect.
3. Re-run the randomization envelope and the H₂S baselines on r1.
4. Update `015-testbed-support.md` to r1, with a diary entry.

Acceptance: 16 draws complete with no failed steps, or each failure is explained; baselines are recorded in their
experiment diary.

### M1 — Standalone package

1. Move the package's tests from `core/tests/` into `domains/process-control/tests/{small,medium,large}`, keeping
   core's test runs and CI discovering them.
2. Declare NumPy; add polars as an optional `historian` extra.
3. Add the Apache-2.0 `LICENSE` and a `NOTICE`.
4. Add `DATA.md`, recording the source, licence and redistribution terms of every bundled dataset (BSM1 tables,
   air-temperature series), and replace any dataset that cannot be redistributed.
5. Add an import-boundary test: `process_control` imports only JAX, NumPy, the standard library and itself.
6. Audit the 12 NumPy imports: none may run on a traced path.
7. Add a package `README.md`, and mark the 2026-05-16 design doc as superseded where it conflicts with the spec.

Acceptance: the package's tests pass from its own folder; Ruff, Pyrefly and the boundary test are clean.

### M2 — Bound model

1. Write and review [ADR 001: Bound process-control model](adrs/001-bound-model.md) before any code.
2. Add the specs, `Params`, `Handle`, `StepStatus` and the `Model` protocol.
3. Add the generic instrumentation protocol and composition, plus equalization adapters for the level sensor,
   ramp-limited outlet pump, and PI level loop with its mode. Each other plant adds its own adapters when it
   migrates in M5.
4. Add `bind`.
5. Bind the equalization tank end to end as the first worked example.

Acceptance (tests):
- `step` compiles under `jit`, `vmap` and `lax.scan`, and runs are deterministic given a key.
- `init` reports `INVALID_INITIAL_STATE` for a failed node policy check or non-finite reset sensor reading.
- Forward-mode gradients flow with respect to `Params` on the example; reverse-mode gradients are deferred to M2b.
- The handle's contents are reachable only through `inspect`.
- A forced solver failure returns a status and finite sensors.

### M2b — Reverse-mode gradients

Tasks:
1. ADR 002: reverse-mode differentiation through the guarded integrator. Compare a bounded lax.scan over the retry and event budget with a custom VJP over accepted segments, measuring forward and backward cost on equalization, BSM1 and H2S.
2. Implement the chosen option, with forward traces bit-for-bit unchanged or a measured NUMERIC CHANGE.

Acceptance: jax.grad of a multi-step rollout loss with respect to Params and actions matches jacfwd and central differences on equalization and H2S, and the forward runtime change is reported.

### M3 — Benchmarks package

1. Create `process_control_benchmarks`, with the gymnax-compatible `Environment`, the benchmark structure above,
   provenance labels and the registry.
2. Split `control_slots`: setpoint latching and loop modes belong to instrumentation in the SDK, while action
   normalisation and encoding belong to the benchmarks.
3. Point the `rl_envs` bridge at the new package.
4. Add boundary tests: the SDK never imports the benchmarks, and neither imports `rl_envs`.

Acceptance: the equalization tank runs as a benchmark through the `rl_envs` bridge.

### M4 — Historian loading

1. Add `process_control.historian`: a mapping from polars DataFrame tags to a model's exogenous and sensor
   specs, resampled to the control period, with gap, shutdown and mode masks.
2. Add replay of a model on a loaded trace.

Historian loading extends `process_control.sysid.resampling` and its canonical `UniformTrace`; it does not add a
second resampler or trace type. Bound-model replay uses that trace in `sysid.runner`. The legacy
`sysid.runner.run_replay` served the benchmark environments until M5 migrated them all to `BoundModel`.

Acceptance: round trip with a synthetic DataFrame; the 015 historian loads through it with the same arrays the
project builds today.

### M5 — Rebuild the benchmarks on Flowsheet

One benchmark per step, each followed by its project migration. Order: equalization tank, pH neutralization,
chlorine, reject water, dewatering, membrane fouling, drinking-water train, anaerobic digester, combined N+P,
BSM1, BSM1-AvN, H₂S.

For each benchmark:
1. Bind its plant with `bind`.
2. Reduce the benchmark to its datasheet, constants and scenario.
3. Record trace differences against the old code.
4. Meet the acceptance rule above.

The H₂S benchmark adds three tasks:
1. Move the r1 constants and the randomization table from the project into the benchmark.
2. Fit synthetic exogenous streams to the historian's statistics. The fitting script stays in the project; the
   fitted constants go in the benchmark.
3. Re-run the 015 scorecard through the historian loader.

Finally, delete `process_control.benchmarks`.

Status (2026-12-15): all benchmarks are rebuilt and `process_control.benchmarks` is deleted. To close M5:
1. Done: removed `sysid.runner.run_replay`, which M4 kept only for unmigrated benchmarks.
2. Done: interval quantities are accepted ledger integrals read as sensors (`IntervalIntegral`); membrane,
   drinking water and dewatering charge them, cleaning clocks reset on their events, the anaerobic digester
   keeps its rate objective and H₂S its held rate × step.
3. Done: a registry-wide contract test traces every benchmark's reset and step.
4. Done: the default suite fails over 2,400 CPU-seconds (8 cores × 5 minutes).
5. Done: the core pointer is bumped and `process-control-baselines` migrated.

### M5b — SDK step performance

The rebuilt steps run 8–25× slower than legacy on membrane fouling, dewatering and H₂S. Profiling attributes the
gap to the step's structure, not to the plants: far larger HLO, branches lowered to per-lane selects under
`vmap`, event location synchronised across lanes, and unconditional auto-reset and reward work.

1. Write an ADR for the step redesign, carrying the M5 instruction counts, HLO counts and ablations as its
   evidence.
2. Commit the throughput harness with per-lane keys, and track every benchmark against a recorded baseline.
3. Implement the ADR, one measured change per commit, with traces bit-for-bit unchanged or a measured NUMERIC
   CHANGE.

Acceptance: every benchmark runs within 3× of the last recorded legacy throughput at 4 and 256 lanes.

Status (2026-12-17): closed on attribution, by Andy's decision; the 3× gate is not met for every benchmark.

- **Where the gap comes from.** Matched instruction counts per lane-step at 256 lanes put plant derivatives plus
  RK arithmetic at 0.3–6% of a current step. Most legacy synthetic plants took one discrete update per step,
  where the rebuild integrates with RK4, which accounts for up to 4×. The rest is a roughly fixed per-step SDK
  cost:
  - event guards and the locator;
  - policy and validity checks;
  - reset and the auto-reset select under `vmap`;
  - sensors that feed observations, reward and metrics;
  - scenario.

  Plants with heavy physics hide that cost, and tiny ones expose it: BSM1 is 1.23× legacy, pH 3.7×, and
  dewatering 13×.
- **Changes made:**
  - B3 stage checks (ADR 006), worth 1.0–1.56×;
  - removing the per-interval `lax.cond` in `scan_intervals`, which cut instructions by 46% for H₂S, 46% for
    chlorine, 42% for pH and 12% for combined_np.

  H₂S trajectories shift within the parent build's own rounding sensitivity. Status and event leaves match, and
  output statistics are unchanged. The other benchmarks stay bit-for-bit.
- **Dead ends:**
  - lazy reset is exact but 1% slower at 256 lanes;
  - hoisting the constant reset gave no gain;
  - batching the locator cannot pass callables through `lax.map`.
- **Gate share at 256 lanes** (wall-clock, orientation only):

  | Group | Benchmarks |
  |---|---|
  | Passing | pH, reject water, BSM1, combined_np and BSM1 AvN |
  | Below the gate | H₂S 56%, chlorine 53%, membrane 34%, equalization 27%, dewatering 20%, drinking water 18% |
- **What would still pay off:** making event location and guards opt-in for plants that declare no events, and
  a lighter environment layer. Both touch SDK contracts.

### M5c — Continuing control

A plant has no episodes: each lane runs one unbroken trajectory, and `reset` only initialises it. Today every
benchmark resets inside `step` on a time limit or a held failure, which hides numerical failures as restarts.
Andy's decisions (2026-12-17):

- A numerical failure is an error, not an episode end: the lane holds its last good state and retries, `info`
  reports the failure, and canonical rollouts and tests must record none.
- A tank running dry is a plant state with a cost, not a solver failure.
- Disturbances recur at random, with per-type rates, magnitudes and durations.
- Time limits belong to the training loop's `episode_cutoff`, reported as truncation.
- `step` keeps gymnax's `done`, always `False`.

1. Remove the time limits from membrane, drinking water, H₂S and equalization.
2. Stop resetting in `step`: return the stepped state, report failures in `info`, and delete `auto_reset`.
3. Make holdup depletion non-terminal: a dry tank saturates, the benchmark charges a cost, and `DEPLETED` leaves
   the solver failure codes.
4. Replace fixed disturbance event lists with recurring random events, whose defaults match each benchmark's
   current schedule.
5. Migrate `process-control-baselines` and bump the core pointer.

Acceptance: no benchmark resets in `step` or reports `done`; canonical rollouts and tests record no held
failures; every validation suite and historian replay passes with tolerances unchanged; throughput is
re-measured at 4 and 256 lanes against the M5b baseline.

### M6 — System identification

1. Lift the 015 machinery into `process_control.sysid`:
   - windows, and block checks with Rule 1 tolerances;
   - Rule 2 regressions;
   - Sobol and cross-entropy parameter search, batched over `Params`;
   - scorecard metrics (setpoint-move responses, cost log ratios, loop statistics, dynamics);
   - a fidelity report.
2. Make near-optimal sets and randomization ranges standard outputs.
3. Make historian replay follow the plant's operation: logged setpoints apply at their timestamps, manual
   outputs force from their logged values, input clips are explicit and counted, and held, sensor-invalid and
   exogenous-invalid steps count as failures.
4. Add paired-trace diagnostics to the fidelity report, comparing a model with the historian: the first
   departure in float64, the state term that departs, and an intervention test that makes one suspected cause
   match and checks the gap closes.
5. Rewire 015 onto it, and re-identify H₂S on the rebuilt model.

Acceptance (revised 2026-12-15): the re-identified H₂S model passes Rule 1 against the historian on every 015
span. The original "015 reproduces r1's comparison table" compared against unvalidated code that is now deleted.

Status (2026-12-17): closed with a documented limitation, by Andy's decision; the acceptance check is not met.
Items 1–5 landed, and experiment 029 in process-control-baselines re-identified H₂S (r12: 128 Sobol plus 32 × 16
cross-entropy candidates, ORP lag searched).

- Rule 1 per span: train passes all 13 checks. The four held-out spans pass 11–12 checks each but fail median log
  H₂S penetration by 0.19–0.28 against the 0.15 tolerance, with the model absorbing too much.
- Seven checks are NOT EVALUABLE and count as satisfied, by Andy's decision:
  - heldout_winter has no scored inlet H₂S below 2 ppm;
  - the three post-outlet-change spans have no rows in either bleach-pump regime.
- Leads, none of them confirmed:
  - a post-event pH residual already present at warmup end (+0.9 after acid clean, +0.5 after media);
  - unverified caustic strength;
  - measured recirculation (FI0872) above the model's fixed 132 m³/h;
  - event-specific contactor transfer, where ×0.9 closes penetration but worsens pH.
- Resolving these needs plant data: raw pH A/B transmitters with calibration logs, a caustic assay, and the
  recirculation pump's rated range. The 029 diary records the evidence.

### M7 — State estimation

1. Add an ensemble Kalman filter over a model's handle, extended with drifting `Params`:
   - it forecasts on exogenous inputs and updates from sensors;
   - each state declares its update transform (log space for concentrations);
   - it reports which hidden states and parameters the sensors cannot recover.
2. Add a project experiment (plan, then diary): simulation-to-simulation H₂S validation, with a randomized draw as
   the plant.

Acceptance: matches the exact Kalman filter on a linear-Gaussian model; the H₂S validation is recorded.

Status (2026-12-15): the filter and the bound model's estimation surface landed during M5; the H₂S validation
experiment has not started.

Status (2026-12-16): done. A multistep augmented ETKF matches the exact Kalman filter, with Monte-Carlo-calibrated
tolerances (ADR 007). Experiment 030 in process-control-baselines records the H₂S validation.

- Health: after physical-state and parameter-bound projection, forecasts run clean (0 held, 0 non-finite).
- Identifiability: the two plant sensors identify rank 2 of 17 coordinates, and 90% interval coverage stays
  between 10% and 19%.
- Next: estimating H₂S needs more sensors or a smaller drifting-parameter set before it can recover these
  parameters.
- Note: the projection lives in the experiment, not in `estimation/`.

### M8 — Unit library quality and validation

1. Add structured citation metadata on every unit and law.
2. Add a test that fails on any module without a citation or a marked exception.
3. Fill the missing citations.
4. Review `controllers/` and `strategies/`: standard or published logic stays; benchmark-specific logic moves to
   its benchmark.
5. Give every benchmark a validation suite matched to its provenance label:
   - published plants check their published reference values; find out whether the anaerobic digester has a
     published ADM1 reference to check as well;
   - synthetic plants check conservation of mass and charge, physical states, substep convergence and their
     qualitative behaviour; dewatering's single explicit Euler substep already fails substep convergence: on a 2,400-step
     trace the RK4 references reach its terminal condition and Euler does not;
   - identified plants check Rule 1 against their historian (M6).

Acceptance: the citation test passes for the whole package, and every benchmark's validation suite passes.

Correction (2026-12-16): the 2,400-step terminal split above does not reproduce. Euler, RK4×64 and RK4×128 all
finish with mean `done = 0`. Dewatering's real gap was accuracy: Euler×1's one-interval error was 43× the RK4
reference floor. Dewatering now runs RK4×1, which passes the sensor-scaled accuracy rule.

Status (2026-12-17): done, apart from the H₂S limitation recorded under M6.

- The citation test passes for the whole package, and every published and synthetic benchmark's validation suite
  passes.
- The identified H₂S plant's Rule 1 check lives in experiment 029, because its historian is private customer
  data that this package cannot hold, so the core placeholder test is removed.

### M9 — Agent-facing SDK

1. A catalog listing units, ports, parameters, valid ranges and citations.
2. Errors that name the fix.
3. Provenance records (data hash, versions, decisions).
4. A fidelity report rendered as Markdown.
5. A getting-started guide for building a new plant from a datasheet and a historian.

Acceptance: a fresh agent builds the equalization tank from the guide alone.

Status (2026-12-16): done. Three fresh agents built tanks from different datasheets using only
`docs/getting-started.md`. The third needed no lookups and passes Rule 1 on a bucket-averaged historian. Getting there
fixed Rule 1's point and bucket alignment, which now uses a composite trapezoid over captured substep sensors.

### M10 — Release

1. Resolve the BSM1 influent profiles' release blocker in `DATA.md`: confirm the redistribution terms with the
   rights holder, or replace the files.
2. Audit licences and notices across the package and its dependencies for Apache-2.0.
3. Package `process_control` and `process_control_benchmarks` for installation outside the monorepo, with
   versions and a changelog.

Acceptance: `DATA.md` lists no release blocker, and a benchmark runs from wheels installed into a fresh
environment.

## Execution

- **Codex agents work one milestone at a time on core `main`.** The repository forbids branches and worktrees,
  and two agents in one checkout would collide. M0 runs in parallel because it touches only project files.
- **Every milestone starts with a commit plan the PM approves**, and ends with a PM diff review and an
  independent review before the next milestone starts.
- **Commits** follow the repository rules: about 20 changed lines, conventional subjects, fixes folded into the
  commits they fix, and every number-changing commit isolated and measured.
- **Lessons from M5 (2026-12-15):**
  - Measure throughput alongside accuracy before choosing a numerical scheme.
  - Every agent brief keeps a "Settled decisions" list, re-read after each context compaction and before each
    gate run.
  - A fixup targets the commit that introduced the code it changes, and carries nothing else.
  - No test is deleted until each behaviour it checks is ported or named as dropped.
  - Before acting on a suspected cause of a discrepancy, make that one difference match and check the gap closes.
