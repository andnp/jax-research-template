# Process-control roadmap

Keep the implementation queue limited to open work. Retain trial evidence to explain priorities. The [specification](../SPEC.md) and [decision records](adrs/) define SDK contracts.
The goal is to turn a P&ID, equipment sheets and historian data into a JAX testbed for screening RL controllers.
Model the interactions that could reverse a policy decision. State the operating envelope and uncertainty of each conclusion.

## Direction (2026-12-17)

In both blind trials (evidence below), LLM authors given the SDK built less accurate simulators than authors writing standalone JAX. The [SDK review](#evidence-from-the-sdk-review-2026-12-17) traced this to two causes: the SDK could not express the trial plants, and it accepted wrong wiring silently. The parts that earned their place were checks: status reported as data, located spill and dry-tank events, port and schema validation, and integrated transfer ledgers.

Treat the SDK as a small kernel plus checks. Add author-facing equipment only for what the trial plants need, and grow it further only when a blind trial shows it improves authoring accuracy over standalone code with the same checks. Until then, do not widen the catalog, add benchmarks or start site work on top of the SDK.

## Next implementation sequence

Work top to bottom. Each item points to its section; finish its exit check before starting the next item unless the item says it may run in parallel.

1. **[M5d — Make silent failures loud and fix correctness bugs](#m5d--make-silent-failures-loud-and-fix-correctness-bugs).** Every item is a small reproducible defect, two of them regressions from M5c step 3. Fix with a failing test first.
2. **[M5c — Continuing control follow-up](#m5c--continuing-control-follow-up), items 3–4.** Migrate `process-control-baselines` once, onto the core revision that contains the M5d fixes.
3. **Acceptance suite.** This is the measuring stick for everything after it, so it comes before any redesign.
   1. **Start with the [cross-family audit](coverage.md).** Establish common acceptance checks on equalization, active-dose pH and dewatering first. Then resume Step 3. Extend the [tested single-vessel balance](../tests/medium/test_process_control_spill_accounting.py) to the two-vessel fixture. Use [liquid transfer ledgers](../src/process_control/conservation/transfers.py) and [interval checks](../src/process_control/conservation/balance.py) as in the [guide](getting-started.md). Prove water and tracer closure at vessel and plant scope.
      Resolve the dry-state dependency cycle explicitly. Both default service draws depend on inlet supply. Specify how a sampled B-to-A pump reserves available inventory at low level. Verify starvation and refill before relying on the wet-only R-2 diagnostic.
      Known constraint (M5d, 2026-12-17): `recycle_draws` covers only flows returned to the same holdup, and the existing `Node.step_sampler` cannot break the B-to-A loop, because `Flowsheet._resolve_impl` samples only after every node inlet is resolved while `VariableHoldup` draw flows depend on all local inlets. A working design needs the sampler to declare which inlets it reads and the holdup to evaluate a sampled draw separately from its interlocked draws. Replace the existing draw evaluation rather than adding a second path beside it.
   2. Package the checks as an executable acceptance suite. Require a frozen fit, all N+1 boundaries, independent scoring, JIT and batched rollouts with a changed command. Verify actual SDK state evolution and count held, invalid and failed intervals. Include deliberate unit, timing and wiring errors that must fail.
   3. Make the suite build-agnostic. It must score an SDK build and a standalone JAX build through the same small adapter (initial state, compiled transition, sensor readout, integrated transfers, parameter vector), so both trial arms face identical gates. Ship it as a public tool an author can run on their own build.
      Status (2026-12-18): `process_control.acceptance` implements the [ADR 008](adrs/008-acceptance-adapter.md) adapter and all eight gates (G1 `boundary`, G2 `heldout`, G3 `batched`, G4 `closure`, G5 `spill`, G6 `delay`, G7 `faults`, G8 `accounting`), each tested on standalone pure-JAX builds with its negative controls; G7 detects all nine ADR faults while the reference build passes. Still open: a `BoundModel` adapter (needs explicit initial state and integrated transfers from `BoundModel.step`, after M5d item 14 lands), porting the T-101 and R-2 trial oracles as fixtures, and running the suite on the existing SDK builds.
4. **[M5e — Author-facing layer for the trial plants](#m5e--author-facing-layer-for-the-trial-plants).** Replace, do not add beside, the current authoring path. This absorbs the earlier item "publish a tested authoring example": route the T-101 pump voltage through the action interface, true head for gravity drainage at integration stages, and a held recycle command sampled from physical state. Show where each timing rule comes from. Change only sensor lag and confirm identical physical trajectories. Test failure reporting separately.
5. **[Milestone 4](#4-run-the-fresh-author-exercise-and-validate-replay) with three arms.** Repeat the blind T-101 and R-2 exercise with (a) standalone JAX, (b) the M5e layer, and (c) standalone JAX plus the public acceptance suite only. Predeclare the gates and the decision rule: if (c) matches (b), the SDK's value is the checks, so stop growing the equipment library and invest in checks instead. Repeat Step 4 before widening catalog coverage.
6. **Hold until item 5 reports:** catalog widening beyond what M5e needs ([milestone 1](#1-make-the-catalog-useful-before-construction)), the [milestone 3](#3-commission-a-multi-unit-plant-with-independent-invariants) H₂S extension and controller screening ([milestone 5](#5-test-whether-the-controller-ranking-survives-plausible-alternatives)). Use milestones 1–2 for specific discoverability and fitting issues the trials expose. Site evidence ([milestone 6](#6-resolve-the-h₂s-evidence-gaps-before-drawing-site-conclusions)) and release rights ([M10](#m10--external-release)) can proceed independently.

Paths under `src/process_control/` are relative to this package. Project paths refer to
`projects/process-control-baselines/` in the research monorepo. Keep private inputs and site results there.

## Evidence from T-101 · single tank

Four fresh Luna authors used [Quanser geometry and calibration](https://www.quanser.com/products/coupled-tanks/) with a synthetic diagram and historian. Both trials used core `32692e50`. Local evidence under project `results/` is gitignored. See `tank-authoring-32692e50/{REVIEW,COMPARISON}.md` and the frozen scores. Author reports alone proved unreliable.

None of the four first transitions compiled under JIT. Both SDK authors used handwritten Python RK4 with unused SDK objects. A passed hidden accuracy, B dropped the terminal boundary. Both standalone authors passed accuracy. On retry we explicitly required JIT and actual SDK dynamics for A/B, keeping fits fixed.

| Assisted build | Hidden level RMSE (mm) | Peak (mm) |
|---|---:|---:|
| SDK A and B, identical predictions | 1.526334 | 3.252101 |
| Standalone C | 0.000019 | 0.000031 |
| Standalone D | 0.291007 | 0.494466 |

All passed 180 intervals at 2 mm RMSE and 5 mm peak limits. Independent batched wrappers confirmed the 30 s command first affected the 32 s reading. Blocking discharge gave 26.4 mL gain over 2 s at 4 V. Only the SDK builds exposed structured solver status. B reported near-zero historian error where replay measured 1.659 mm RMSE.

Both SDK builds used empty action interfaces and held discharge from the predicted sensor for 2 s. That approximation reproduces their predictions within 0.00011 mm. C matched the generator’s 20 ms integration scheme and effectively its coefficient. The gap depends on modelling choices. Sensor lag could now change simulated drainage.

## Evidence from R-2 · two vessels with recycle

Four new Luna authors had explicit JIT and batching requirements from the outset. **The session restarted during SDK authoring.** Iris and Elm are recovered snapshots without confirmed handoff. Elm lacks a fit script and report. Both standalone submissions were complete. See project `results/recycle-blind-32692e50/` for the packet, evaluator, scores and source.

| Build | Level RMSE (mm) | Peak cumulative spill error (L) | Independent review |
|---|---:|---:|---|
| SDK Iris | 734.14 | 3,311 | Wrong pump scaling, depth returned as volume, LT-11 derived from tracer mass. Fit compares different time boundaries and never reaches rollout. |
| SDK Elm | 0.00254 | 88.97 | Accurate inventories. Endpoint spill rate applied to the entire crossing interval. |
| Standalone Moss | 0.0510 | 2.83 | Clips excess without fully accounting for spill. Worst minute loses 2.78 L from the water balance. |
| Standalone Pine | 0.00211 | 0.00043 | Only numerical pass. Tracer substeps recompute recycle while water uses the specified minute hold. |

All compiled and isolated the one-sample delay across three 24-minute scenarios. None flagged a nominal failure. The evaluator checked tracer inventories against an independent adaptive solver. An integrated tracer ledger remains open.
Reconstructing spill from Elm’s starting inventories and held rates reduced peak error to 0.00244 L in a diagnostic calculation. A subsequent diagnostic using an accepted spill ledger reduced the peak to 0.00196 L on the original fixture (project `results/recycle-blind-32692e50/elm-integrated/`). The original score stands. This shortcut depends on constant rates.

These small synthetic trials establish neither an SDK advantage nor a general standalone advantage. They tested authoring and replay. Controller ranking, development time and site fidelity remain unmeasured.

## Evidence from the SDK review (2026-12-17)

Four independent read-only reviews of core `c3cf79ca`: forensics of the trial builds above, an LLM author building the T-101 task from the public docs alone, a correctness audit, and an API surface audit. Their reproduction scripts were scratch files; each defect is restated in M5d with enough detail to reproduce it.

**Why SDK authors did worse.** Observed in the trial sources and confirmed against current code:

- **The plants could not be expressed.** `VariableHoldup` draws are prescribed signals only (`src/process_control/units/holdup.py`, class docstring and `_draw_flows`). There is no pump curve, orifice, valve or gravity-drain law; the only state-dependent outflow is a weir on the overflow. Both T-101 SDK authors therefore computed discharge from the predicted sensor and held it for 2 s, which reproduces their whole 1.5 mm error. Both first wrote handwritten RK4 beside unused SDK objects.
- **Authors copied the only example.** All four SDK builds reproduce the [guide](getting-started.md) tank nearly line for line: `actuators={}`, `actions=()`, a prescribed `q_outlet`, flows in m³/h and time in hours. [SPEC.md](../SPEC.md) shows the intended `Plant`/`CylindricalTank`/`GravityOrifice` API, but marks it unavailable, and an author will try to import it.
- **Rates were exposed without units or timing.** `inspect()` and flowsheet reports give instantaneous rates with unit `None`. Elm multiplied an endpoint spill rate by the whole interval (89 L error); integrated ledgers give 0.002 L. Ledgers now exist but are opt-in.
- **State is read only through free-form sensor callbacks** (`read(plant, inlets, inputs, report)`), so authors computed levels by hand. That produced Iris's depth-for-volume error and fed sensors back into physics.
- **Too many concepts.** The T-101 task needed about 130 lines and 45 SDK concepts against 34 lines of standalone JAX. For comparison, there are two vessel paths (`units/tank.py` and `units/cstr.py` cannot join a flowsheet and are used only by tests), two stream types (`transport.py` and `streams.py`), three control-loop mechanisms, six ways to express timing, four ways to express drift, and dead code (`signal_bus.py` has no importers). (2026-12-17: `signal_bus.py`, `units/tank.py` and `units/cstr.py` have since been removed.)

**Wrong wiring that runs** (checked by building deliberately wrong models): two tanks with a draw named `outlet` share one `q_outlet` signal; a sensor callback returning volume instead of level runs; an unknown `SensorBinding.source` is accepted; made-up unit strings are accepted; a mistyped fit path is skipped. Unknown ports, schema mismatches, input-key typos and a flow declared in L/min do fail early with useful messages.
   - Status (2026-12-19): scoped `Plant.bind` input routing, typed `Measurement` references, unit registry validation, and `ParameterSpace` path validation resolve the demonstrated wiring and declaration errors.

**Sound on inspection and by test:** capacity spill (exact on the SPEC case), wet-floor events without recycle, event location and arming, the lag chain, the weir law, PI anti-windup, driver accounting (rejected trials never commit quadratures; failed steps hold the whole handle) and exogenous NaN holds. Chemistry closures, sysid, the historian loader, estimation and per-unit kinetics were not reviewed in depth.

## M5d — Make silent failures loud and fix correctness bugs

Each item gives the defect, a reproduction and the expected behaviour. Write the reproduction as a failing test, then fix it in the smallest commit. Any fix that changes a benchmark trajectory is a NUMERIC CHANGE in its own commit with before/after numbers, and validation tolerances are never loosened. Line numbers are as of `c3cf79ca`; search by name if they have moved.

Regressions from M5c step 3 (fix first):

1. **Wet-floor interlock counts recycle returns as supply.** `VariableHoldup._draw_flows` takes `supply = max(sum(inlet_flows), 0)`, which includes recycle returned on an inlet, while recycle draws are excluded from the scaled demand. Reproduce: makeup inlet 1, recirculation draw 6 listed in `recycle_draws` and returned on an inlet, blowdown draw 3, `V=0.6`, `V_min=0.5`. Today the interlock fires, blowdown stays 3, `dV/dt = -2` at the floor and the step returns `RETRY_EXHAUSTED`. Expected: supply excludes recycle returns, blowdown is scaled to 1 and the volume holds. Also handle negative inlets (evaporation): `holdup_policy` documents a cap on negative inlet flows that no code applies; make the code or the docstring true.
2. **The cycle error does not name the fix.** Since every draw is interlocked unless listed in `recycle_draws`, the R-2 recycle wiring from the Elm build (project `results/recycle-blind-32692e50/elm-integrated/current-core.txt`) now fails `build_flowsheet` with "field dependencies form a cycle" (`field_graph.py`, `_cycle_message`). When a cycle passes through a holdup's draw interlock, say which draw to list in `recycle_draws`. Test with the R-2 wiring.

Silent wrong wiring:

3. **Implicit global signal routing.** `flowsheet._route` falls back to `node.inputs.get(port, port)`, so an unrouted input port reads a plant-wide signal named after the port. Two holdups each with draw `outlet` both read `q_outlet`. Expected: unrouted ports are rejected at build, or default to an instance-scoped name; a signal read by two nodes must be declared shared.
4. **Fit paths that match nothing are skipped.** `ParameterSpace.decode` (`sysid/parameter_space.py`) leaves unmatched leaves unchanged, so a mistyped path yields identical scores for every candidate and a plausible fitted value. Expected: construction validates every path against the parameter tree and names the nearest valid path.
5. **Clipped actions are not reported.** `BoundModel.step` clips actions to `ActionSpec` bounds (`model.py`, around line 293) with no flag in `StepStatus`; a 50 V command realizes 10 V with `held=False`. Expected: a per-action clipped flag in status or info.
6. **Units are unchecked strings.** Sensor, actuator and input units are only compared for equality, so `"furlongs"` is accepted, and `SensorBinding.source` is never read (`instrumentation.py`, around line 204). Expected: reject unknown units against one declared unit registry; validate `source` against the model's state, or delete the field. Decision (2026-12-17): the registry maps each label to its dimension and SI scale and validates only, so M5e can build unit conversion on it; `source` is removed in M5e item 3, where typed measurement references replace read callbacks, rather than by editing 129 construction sites twice.
   - Status (2026-12-19): the unit registry validates declaration units, and typed `Measurement` references replace the unused sensor source field.
7. **Replay does not compare clocks.** `replay_bound_model` (`sysid/runner.py`) never compares `HistorianMap.sample_period` (seconds) with the bound `control_period` (hours by convention); a 2-minute model period replayed against 2 s data reports zero failures. Expected: a mismatch fails with both values and units.

Actuator behaviour:

8. **A pump with a positive minimum cannot be switched off.** The ramp-limited actuator clips commands to `[min_output, max_output]` (`actuators/ramp_limited.py`, lines 58 and 62), so with a 2 V minimum a 0 V command realizes 2 V and a controller cannot stop the pump. Expected: an explicit off state below a minimum running output.
9. **A stopped ramp-limited pump never restarts** when `ramp_rate·dt < stop_output` (`instrumentation.py`, around lines 303–313). Reproduce: min 0, max 100, ramp 10/h, stop 5, `dt` 0.25 h, command 50: output stays 0 every step. The H₂S scrubber passes `stop_rpm` to this pump; check whether its configuration triggers this.

Numerical correctness:

10. **ETDRK4 ledgers disagree with the state.** `etdrk4_trial` (`integration.py`, around line 173) integrates ledger rates with RK4 weights while the state takes the exponential step. Reproduce: `dx/dt = -10x`, ledger rate `10x`, `dt = 1`: one substep gives ledger 1.712 against a state change of 0.99995 (four substeps: 1.011; RK4 with 100 substeps matches). BSM1 AvN defaults to ETDRK4 (`bsm1_avn/config.py`) and its compliance values read these quadratures.
11. **Gradients ignore event resets.** The custom JVP replays accepted segments (`integration.py`, `_replay_accepted_path`, around lines 523–578) without applying `registry.reset`. Reproduce: `dx/dt = 1`, `dy/dt = x`, an event resetting `x` to 0 when it crosses 1, `x0 = 0.3`, 2 h: the primal gives `y = 1.3` but `d y / d x0` is 2.0 against 1.0 analytically and by finite difference. The membrane unit uses resets for backwash and CIP (`units/membrane.py`), so any gradient-based fit through a backwash is wrong.
12. **Float32 clocks drift.** Accumulating `time_h += 1/60` in float32 (`scenarios/tabular_influent.py`, around line 178, and benchmark clocks) reaches 8,737 h instead of 8,760 h after a year. Expected: derive time from an integer step count.
13. **Projections create unrecorded mass.** `BoundModel.step` advances without `observe_projection`, so projection floors such as the digester's `min_x_bio` (`units/anaerobic_digester.py`, around lines 439–448) and the layered settler (`units/layered_settler.py`, around line 170) inject mass that no ledger sees; digester biomass can never wash out. Expected: projection terms appear in the ledger and in info; revisit the floor. Finding (2026-12-17, while adding `StepStatus.projection_delta`): in 200 full-feed digester steps, projections fired in 55 intervals with a total absolute correction of about 1,346 (plant state units) on substrate, VFA, inorganic carbon and alkalinity, while the biomass floor itself never fired. Before trusting digester balances, find out why those states are driven below their floors (step size, stiffness or a rate law) rather than clamping them. Correction (2026-12-18): a follow-up probe (feed 800 m³/d, temperature 40 °C, 200 hourly steps) did not reproduce that figure and found only alkalinity projected, in 10 late intervals once the buffer is exhausted (VFA 123 → 1,836 mg/L; alkalinity 1,854 → 0 near step 187), adding about 142 mg CaCO₃/L in total, eight times that interval's alkalinity outflow. The total is the same at 8, 16, 32 and 64 substeps, so it is not integrator overshoot. The cause is `alk_reaction` (`units/anaerobic_digester.py`, around line 266), which keeps consuming alkalinity for acid production after none is left; `inorganic_carbon_state` is also undefined at zero alkalinity. Fix: bound acid neutralization by the available alkalinity so excess acid stays as VFA and lowers pH, and define the carbonate state at zero alkalinity; the floor should then stop firing.
14. **End-of-interval values are held across the interval.** The actuator output at the end of an interval is applied over the whole interval, and sensors see the end-of-interval truth (`model.py`, around lines 338–342 and 436–438). An equalization ramp from 50 to 75 m³/h delivers 18.75 m³ instead of 15.63 m³; a first-order sensor with `dt = τ` on a linear ramp reads 0.63 instead of 0.37. `capture_substeps` helps sensors but not actuators. This is the ADR 001 design: decide whether to integrate actuator dynamics inside the interval, record the decision in an ADR, and test it. Decision (Andy, 2026-12-18): integrate actuator dynamics inside the interval as plant state, so delivered flows follow the ramp or lag; record it as an ADR 001 amendment, and land each benchmark whose trajectory moves as its own NUMERIC CHANGE commit. Cost (2026-12-18, paired 100-step medians at 256 lanes): equalization −11%, combined N/P −31% (96k → 66k env-steps/s) for output changes below 1e-5 relative. A ramp's end time is known in closed form, (target − output) / ramp rate, so locating it by bisection over full plant trials is avoidable work. Follow-up completed (2026-12-18): ramp completion is scheduled as a per-lane timed interval split; other physical surfaces remain located events. Under 100 steps, three timed repeats, `NPROC=1`, and cores 16–19, combined NP at 256 lanes improved from a median 46,519 env-steps/s (range 35,563–56,361) to 66,397 (61,835–69,002); digester at 4 lanes improved from 89,403 (79,817–92,911) to 145,802 (139,844–147,405). The reject-water noise-free fixture changed only near zero reject flow (maximum `q_reject` delta 1.12e-7); published BSM1 references and M8 validation suites passed.
   - Scope note (2026-12-18): defer `MeteringPumpInstrument`'s discrete transport-delay history. This work integrates continuous ramp and lag states; the pH dose-line delay needs a separate delay-line contract and retains its current interval behavior.
15. **Latent:** `Flowsheet.advance` builds step-sampler inputs without `context.modes` (`flowsheet.py`, around lines 381–382); a sampled node that reads a mode port would raise `KeyError`.
16. **Documentation drift:** ADR 001 still mentions `DEPLETED` (removed in M5c) and shows `ActionSpec` without its required `target` and `bind` without `substeps`, `initial_state` and `initial_modes`.
   - Status (2026-12-19): ADR 001 now has a dated `Plant.bind` amendment and labels the former declaration path as historical.

**Exit check** — every item has a regression test that failed before its fix; process-control small and medium tiers, the RL bridge tests and the validation suites pass at unchanged tolerances; NUMERIC CHANGE commits list the affected benchmarks with before/after values.

## M5e — Author-facing layer for the trial plants

Build only what the T-101 and R-2 plants need, on the existing kernel (`BoundModel`, flowsheet, events, ledgers), as the one authoring path. Delete or hide the paths it replaces in the same change; do not keep old and new side by side.

1. **Equipment an engineer reads off a P&ID:** tank (geometry, overflow and dry interlock built in), pump with a curve and a command, orifice or gravity drain, control valve, pipe transfer between vessels, and boundary reservoirs. Head-driven laws are evaluated at integration stages, not sampled once per interval. Each piece owns its policy, modes and parameter defaults.
2. **One flow law per unit.** Today a custom `ContinuousUnit` writes its outflow law twice, in `evaluate_group` and in `derivatives`, because `derivatives` does not receive the unit's resolved outlets (`units/contract.py`). Derive state rates from declared transfers so a unit cannot be inconsistent with itself.
3. **Measurements reference typed state,** for example `measure("LT101", tank.level, unit="cm", lag=…)`, with dimensions checked, instead of free-form read callbacks. A generic passthrough readout covers anything else.
4. **Explicit time and engineering units.** Seconds at the authoring boundary, quantities converted once at construction, no hard-coded m³/h in hydraulic laws (`units/hydraulics.py`), and `inspect()` reporting units. Build conversion on the M5d registry (`src/process_control/unit_registry.py`, label → dimension and SI scale). Temperatures use an offset, basis qualifiers remain distinct dimensions, and conversion is checked at `Plant.bind` for settings, actions, exogenous inputs, loop parameters, and measurements. (Status, 2026-12-20: registry labels include `s`, `min`, `mA`, `m3/s`, `mL/s`, `m2`, and `m3/min`; measurement references declare or derive source units, `ScaleReference` declares its output unit, and interval integrals derive their amount unit from ledger rates.)
5. **Signals scoped to equipment instances,** with actions bound to an actuator port (see M5d item 3). `Plant` declarations (`Measurement`, `Action`, `Exogenous`, and `PIDLoop`) compile through `Plant.bind` into kernel-private records, replacing the former interface, public instrumentation, and routed-signal declarations.
   - Status (2026-12-19): `Plant.bind` derives action and exogenous order from equipment declaration order:
     - `combined_np`: actions `aeration`, `iron_dose`, `recycle`; exogenous `influent`, `temperature_k`, `influent_flow`, `q_underflow`, `q_no_clarifier_waste`, `q_return`. Recycle/iron integration-event indices swap.
     - `drinking_water_train`: exogenous `feed`, `raw_turbidity`, `temperature_k`, `flux`, `air_scour`.
     - `bsm1`: exogenous `influent`, `temperature_k`, then each handle drive at its reactor or splitter; actions are unchanged.
     - `bsm1_avn`: exogenous `influent`, `external_carbon`, `temperature_k`, `drive_kla_1`, `temperature`, `drive_kla_2`, `q_underflow`, `drive_q_r`, optional `drive_q_w`, `influent_flow`, `influent_n_rate`.
     Earlier RL runs indexing these models' actions or exogenous inputs by position are not comparable.
   - NUMERIC CHANGE (2026-12-19): BSM1 reactors sharing an open aeration action now follow one lagged kLa. Sensors change by up to 4.4e-2 relative; the mixing-energy metric changes by up to 0.24 relative.
   - NUMERIC CHANGE (2026-12-19): the packaged BSM1-AvN initial state was regenerated, changing it by up to 2.3e-4 relative (from `af7eb98d`).
   - Status (2026-12-19): the H₂S scrubber now binds through `Plant.bind`; instrument keys changed from `<name>_sensor` to `<name>`, `caustic_loop` to `caustic`, and `caustic_actuator` to `scrubber.caustic_flow`, among others. All 12 benchmarks and the T-101/R-2 builds now use `Plant.bind`; slice-3 deletions are complete.
6. **Integrated transfers by default:** every outlet and overflow reports interval volume and component mass; instantaneous rates are labelled as such.
   - Status (2026-12-19): every liquid outlet has an automatic ledger named `<node>.<port>`, and the duplicate hand ledgers are removed. NUMERIC CHANGE: bsm1 moves by at most 3.9e-13 relative, combined N/P by 7.5e-8 (observations 7.5e-9) and dewatering by 2.9e-7 (observations 1.2e-7), from XLA fusion around the extra outputs; equalization, H₂S scrubber and reject water are bitwise identical.
   - Status (2026-12-19): automatic external liquid inlet ledgers are named `<node>.<port>@in`; `BoundModelBuild` derives holdup water/component inventories and transfer routes from the accepted ledgers, and `ExternalTransferRoute` is removed. NUMERIC CHANGE: a synthetic held-flow comparison measured a maximum RK4-versus-zero-order-hold difference of 1.9073486328125e-6 m³ in float32 and 8.9e-16 m³ in x64.
   - Status (2026-12-19): derived water/component scopes cover `VariableHoldup`; the only other volume state in the benchmark matrix is the H₂S scrubber sump, whose makeup, caustic, bleach and evaporation feeds are internal to `ScrubberPlantUnit`, so its G4 remains unavailable until those feeds are exposed as ledgers during the H₂S `Plant.bind` migration.
7. **Fitted parameters declared on the equipment** (for example `cd=Fitted(0.6, bounds=(0.3, 0.9))`), collected into the parameter space automatically. This replaces both `ParameterSpace` (paths into `Params`, bounds) and `CalibrationParameterSpace` (flat vector with initial value, scale and group), which recorded the same per-parameter bounds but were not interchangeable; merge them through this declaration rather than by substitution. Status (2026-12-19): the core merge is at `1fac9137`; `Fitted(...)` generates equipment parameter coordinates (`17f4b3bb`), and the project's `h2s_chemistry_fit.py` has migrated. `ParameterCoordinate` carries path, bounds, scale, group, unit and source, and `ParameterSpace` takes a template whose values are the initial vector.
8. **One front door:** populate the package exports; replace the [guide](getting-started.md) example with an actuated T-101 tank, including fit and batched rollout, in at most 60 lines; add the R-2 recycle example; make the SPEC example real or remove it.
   - Status (2026-12-19): the guide examples use neutral synthetic plants so they do not pre-solve the Milestone 4 blind trials, on Andy's decision. The reference trial plants remain executable in the core acceptance tests.
9. **Delete the parallel paths** once callers move (keep `ConstantContext` beside `PrescribedContext`: it declares no input signal, so it is not a duplicate): the `Transport`-based disturbance path (rebase onto `Stream`), one controller-binding path and one sensor/actuator adapter layer. Move generic benchmark adapters (feed source, passthrough pump, lagged actuator) into the SDK.
   - Status (2026-12-19): slice-3 removed `Instrumentation`, `SensorBinding`, `ActuatorBinding`, `LoopBinding`, `InputSignalSpec`, `ActuatorPort`, `LoopSetpoint`, `actuator_output_signal`, `PassthroughActuator`, and public `model.bind`.
   - Status (2026-12-20): the event-enabled R-2 compile profile fell from 20,668 to 9,072 StableHLO lines at one lane (25,330 to 11,560 at two lanes); first-call time fell from 10.945 to 7.590 s (26.575 to 16.120 s at two lanes) on a loaded host. A scratch `system.stage` counter fell from 108 to 2 calls during lowering. The nested stage JIT changes XLA fusion: `h2s_scrubber` differs by at most 1.71e-5 relative and 1.83105e-4 absolute at ORP sensor stages; the other 11 benchmarks are bitwise unchanged. Event-path and dynamic-Params candidates did not improve compile cost.

**Exit check** — the T-101 and R-2 reference builds use only the new layer, pass the acceptance suite, and contain no handwritten integrator or sensor callback. A fresh agent, given only the public docs, reproduces the T-101 quickstart and passes the suite. The benchmarks still pass their validation suites.

## M5c — Continuing control follow-up

Verify the [continuing-control contract](../SPEC.md) on the core revision used by project callers.

Done on core main (2026-12-17): dry-tank behaviour (every draw interlocked at the wet floor, shortfall priced, depletion status removed: `8d60bbb1`, `796cf665`) and recurring random disturbances (generator `9732d859`/`49576caf`, chlorine `6bfd8614` as a NUMERIC CHANGE, pH `6448cbb1` and equalization `d629e02e` bitwise, fixed schedule removed `65a9ff4e`). Chlorine throughput at 256 lanes fell from 992k to 767k env-steps/s with recurring events on; its regression tests and synthetic validation pass.

3. Migrate project callers with the corresponding core pointer. Check that `done` stays false across former horizons and that only the training loop reports truncation via `episode_cutoff`. Known breakage in `projects/process-control-baselines/` at the time of writing:
   - removed info keys `terminal_cause`, `done`, `terminal_observation`: `tests/small/_fixtures.py:20-22`; `tests/small/test_batched_evaluation_characterization.py:75,155,167`;
   - loops that stopped on `done`/`truncated`, which now stay false: `process_control_baselines/rl_comparison.py:137`, `evaluation.py:112,129`, `online_budget.py:96,116,320,378`, `avn_rl.py:124-125`;
   - the removed `disturbance_events` config field (replace with `disturbance_specs`, a tuple of `DisturbanceSpec`): `compare_rl.py:46,51,62`; `process_control_baselines/envs.py:19,61,64`, `rl_comparison.py:74,160,182,218,228,311,335,355,363,375,381,391`, `rl_evaluation.py:50,55,61,64,124,127`, `validation.py:71,75,80`; `tests/small/test_evaluation_scenarios.py:43,56`; `tests/small/test_reporting.py:200`.
4. Run the validation suites and compare historian replay at unchanged tolerances. Report numerical changes separately from throughput regressions. pH throughput at 256 lanes measured between 538k and 876k env-steps/s on a loaded machine against 940k before step 4; re-measure on an idle machine before attributing a regression.

**Exit check** — canonical rollouts record zero held failures and the project pointer is tested against that core revision. Use the [throughput harness](../scripts/benchmark_env_throughput.py) at 4 and 256 lanes against the pre-migration revision. The 3× target in [ADR 006](adrs/006-step-performance.md) is advisory.

Status (2026-12-18): met at core `965e10bf`. All 12 registered benchmarks record zero held intervals and zero non-success statuses over 16 lanes × 2,000 steps at a constant midpoint action; the project suites pass against that revision (364 tests), and the monorepo pointer records it. Throughput was measured only on a loaded machine without the pre-migration baseline, so no regression claim is made.

## 1. Make the catalog useful before construction

If the author cannot discover a documented connection, reproduce it with [catalog.py](../src/process_control/catalog.py) and [its tests](../tests/small/test_process_control_catalog.py). If the packet lacks a plant fact, require a clarification or bounded scenario. Repeat on changed inputs after the smallest relevant fix.

An author needs to choose equipment before a flowsheet exists. A pointer to instance ports or an undeclared parameter range leaves that choice underdetermined.

Work in independently reviewable slices.

1. Specify what an author can know before instantiation. Show purpose, required connections, stream or field requirements, port direction and which counts or names depend on configuration. For a variable-arity unit show the configuration rule and a valid example. Never construct a fake default plant to obtain ports.
2. Extend the existing discovery path with descriptions owned beside the component. Start with one fixed and one configurable example. Keep reflection as the single source of membership. Exercise `query_unit_type`, JSON and Markdown from the same records.
3. Describe one representative parameter per kind before expanding coverage. Include quantity, engineering unit, physical domain with endpoint inclusivity, and citation or reason for an unknown. Distinguish dimensionless from missing units. Separate equipment operating limits from physical constraints and study-specific search bounds. A logged maximum cannot establish a design limit.
4. Join the declarations to configured values. Reject stale declared paths, duplicate declarations, inverted intervals and invalid values with the node, path and corrective action. Leave genuinely unknown bounds visible. Do not silently clip inputs. Preserve existing numeric pytrees and JIT behavior.

**Exit check** — a reader can choose and connect the two fixtures from rendered output, then compare configured ports and units with the prediction. Test known members by name, including Mixer, Splitter and ScrubberPlantUnit. A test that repeats the discovery walk can miss exactly the same classes. Check JSON round trips, Markdown parity, conditional ports, missing metadata and a misspelled nested path. Avoid fixed catalog counts.

## 2. Connect assumptions to the parameters actually fitted

Use [provenance.py](../src/process_control/provenance.py), [parameter_space.py](../src/process_control/sysid/parameter_space.py) and the project's `process_control_baselines/h2s_plant.py` as the starting point. Keep generic descriptions separate from the evidence for a particular installation.

- Produce a host-side assumption table for one small plant. Each row needs a stable configured path, value and unit, evidence kind (measured, datasheet, fitted, assumed or unknown), source locator or hash, reason, and whether it varies. For uncertain values include the basis for any range and dependencies on other parameters. Record the decision that would change if the assumption were wrong.
- Resolve local paths against the actual parameter tree. For example, `liquid.caustic_mass_fraction` on node scrubber corresponds to `.nodes['scrubber'].liquid.caustic_mass_fraction`. An instrument path such as `.instruments['pump'].ramp_rate` belongs to a different branch. Verify against `ParameterSpace.encode` before fitting. Flag unknown, ambiguous, static or non-scalar selections explicitly. Do not infer vector coordinates by sorting display names.
- Use `make_provenance` for input hashes, versions, revision and uniquely named decisions. Include conversion basis, timing convention, fitted coordinate order and the split between fixed inputs and fitted values. Keep file paths and explanatory strings outside JAX state.
- Test round trips on two nodes with the same local parameter name, a nested instrument, an array and a typo. Change one coordinate and prove only the intended leaf changes. Show that a changed input or assumption is visible in the saved evidence.

**Exit check** — given the table and inputs, a second reader can reconstruct the nominal plant and identify every free scalar, its unit and the justification for its range. If a missing fact can reverse the decision, ask for it or bracket it in explicitly labelled scenarios. Leave the verdict open when neither is credible.

## 3. Commission a multi-unit plant with independent invariants

Promote the deterministic two-vessel recycle fixture into a public regression and executable SDK example before expanding the equipment library. The case has two well-mixed vessels in series with a pumped recycle from B to A, a fresh inlet, a product outlet, conservative tracer, a delayed level reading and a bounded pump. Include one controlled overflow case. Make the recycle depend on stored state. Use `build_flowsheet` and the field dependency checks to reject a genuine algebraic loop.

Reuse existing SDK units, instruments and controllers. Promote reusable missing behavior into the SDK before wiring the fixture.

Prepare two separate sets of materials.

- **Author packet** — process diagram with flow arrows and tags, vessel geometry and initial conditions, pump curve or limits, sensor sampling notes, command units, historian CSV and a short control objective. Deliberately omit one noncritical value and flag one ambiguous tag basis. Supply enough independent measurements to detect a swapped tag. Document which clarifications the evaluator may provide.
- **Evaluator packet** — independent balance calculations, expected responses, hidden disturbance and actuator steps, tolerances and scoring rules fixed before the build. Keep the reference wiring and hidden traces out of the author's context. Avoid generating every expected value with the implementation under test.

Keep the fixture's reference wiring, hidden traces and scoring code separate from the public example. The public example must expose integrated transfers and a conservation report, while the evaluator must include a crossing partway through an interval and a negative control with spill omitted. Record the SDK revision and the reference integration settings with each packet.

A separate constant-flow hand-check (override the R-2 pump law for this test) for the evaluator uses m³ and minutes. Start A and B at 10 and 8 m³. Hold fresh, A→B, recycle and product flows at 0.6, 0.8, 0.3 and 0.4 m³/min for five minutes without overflow or saturation. A gains 0.5 m³, B gains 0.5 m³ and total inventory gains 1 m³. This check catches a missing recycle in a vessel balance even when the whole-plant balance passes. Convert flows once at the boundary.

Add tests in increasing order of cost.

1. Check mixer and splitter total and component flows, zero flow, split extremes and nonnegative inventories. Check that an infeasible withdrawal cannot create material. Verify sensor lag changes the reading without changing the inventory.
2. Check each vessel and the plant over multiple accepted steps. Use `conservation/continuity.py` and `inventory_residual(before, after, **signed_integrated_transfers)` with matching shapes. Count recycle once in each vessel with opposite signs. Exclude it from the external balance. Check tracer mass using volume times concentration.
3. Cross the overflow crest and include spill in the external ledger. Use accepted integrated transfers from `ledger.py` for varying rates. Endpoint rate times elapsed time can hide an integration error. Independently check at least one constant-flow interval. Perturb a sign or omit spill in the test oracle and demonstrate a detectable residual.
4. Repeat the canonical trajectory under JIT and batched keys. Check finite endpoints, reproducibility, no numerical holds and consistent trajectories within a declared tolerance. Set tolerances from scale, precision and a tighter integration reference. Include a failure case that proves the harness surfaces a hold.

Use the same held recycle rate for water and tracer at every integration stage. Independently score the water and tracer ledgers. Reject a harness that accepts omitted spill.

For the H₂S extension, inspect `tests/medium/test_process_control_benchmarks_h2s_scrubber.py` and `test_process_control_synthetic_conservation.py` first. Extend to actual overflow with evaporation and external gas/liquid transfers. Count two sulfur atoms per thiosulfate and account for chloride, chlorate and free chlorine. Reuse the matched-start numerical floor.

**Exit check** — the physical checks fail for a demonstrably wrong wiring or missing transfer and pass on the correct trajectory. A good sensor fit alone cannot clear this gate.

## 4. Run the fresh-author exercise and validate replay

Once the fixture is ready, give fresh agents matched author packets in separate, uninterrupted runs. One arm receives the author packet, the [authoring guide](getting-started.md), public API reference and installed package. The comparison arm receives the same packet and JAX environment with no process-control SDK. Keep this roadmap, the evaluator packet and prior submissions private during both exercises. Freeze each first submission before any assisted retry, and keep first-pass and assisted results separate.

Give the author this brief.

> Build a JAX testbed for comparing level controllers from the supplied engineering packet. Show how each tag maps to a physical quantity. Explain which inputs are recorded commands, which are disturbances and which are measurements. State your assumptions and the limits of any conclusion. Return a repeatable command and the results of your checks.

Evaluate in this order.

- Inspect `historian.py` for `HistorianMap`, `TagBinding` and `load_historian`. Verify units, timestamp convention, missing data masks, sample duration and actuator direction against a hand-computed row. Declare warmup, fit and held-out periods before fitting. Keep event boundaries intact.
- Use `BoundModel.init`, `step(handle, action, exogenous, key, params)` and public inspection. Capture returned sensors and status at every interval. In `sysid/fidelity.py`, point prediction i aligns with row i+1 (287 comparisons for 288 rows). Bucket means include the initial sample and use substep trapezoids (288 buckets). Test a ramp that distinguishes the conventions.
- Use `sysid/runner.py` to count failed, invalid and held steps. For new calibration work use `replay_rmse_sum` in `sysid/calibration_residuals.py` with normalized time-by-signal errors, validity masks and failure count. Verify empty support, nonfinite scored data and failed replay cannot win the search. Preserve rejected candidates and their reasons.
- Evaluate hidden steps for response direction, delay, saturation, recovery, inventory closure and held-out error per regime. Report evidence counts and reasons for unavailable checks. Separate a missing SDK capability from a missing plant fact. Fix the smallest general defect, add a regression and repeat with a different packet to test transfer.
- Require a compiled action or command path, dynamic state and command inputs under `jax.jit` and `jax.vmap`. Run a blocked-outlet or equivalent physical check, verify that sensor delay changes only reported sensors, and independently recompute status counts, terminal rows, mass balance and error metrics. Record elapsed authoring time, lookups, human interventions, unsupported guesses and errors that required reading SDK internals. A numerical pass does not excuse a handwritten non-JAX transition or a missing terminal sample.

Change the packet from the public example. Predeclare a common time budget and identical physical gates. Record interrupted attempts separately. Compare usable builds, time to first verified replay, interventions and missed faults.

**Preparing the three-arm rerun.** An inventory of the first trials (2026-12-17) found what must change:

- The first trials ran on core `32692e50`; the guide and API have changed since. Pin a new core revision and record Python, JAX and NumPy versions per trial (R-2 has no `environment.txt`).
- Generate fresh inputs with the seeded generators (`evaluator/generate.py` in each trial directory). Hash every author, arm-specific and evaluator file, including the per-arm `START.md` variants and `standalone-brief.md`, which the first manifests omitted, and hash the score files.
- Isolate arms by filesystem, not instruction. In the first trials, evaluator code and hidden data sat in the same results tree as the author packets, readable by every arm.
- Require `fit.py` and `REPORT.md` from every arm (Elm delivered neither) and a run log with model ID, start and end time, interventions and restarts. The first trials recorded none of these. Rerun interrupted sessions; do not patch them.
- Freeze the first pass before any assisted retry, in a separate directory.
- Arm (c) gets the public acceptance suite ([ADR 008](adrs/008-acceptance-adapter.md)), never the hidden evaluator. Build it first.

**Exit check** — the fresh author produces a runnable, auditable build without private implementation access. The evaluator can reproduce the report and identify any failed gate. If the author had to guess a critical unit or inspect private state, improve the relevant public surface before expanding the equipment library.

## 5. Test whether the controller ranking survives plausible alternatives

Apply the [screening guide](policy-screening.md) to the two-vessel fixture. Read the [screening contract](../../../docs/specs/process-control-policy-screening.md) and [screening implementation](../src/process_control_benchmarks/screening.py).

1. Start with a fixed command and a credible feedback baseline. Add a frozen RL policy only once observation timing, action scaling, constraints, horizon, reward and reset semantics match. Check that changing the action actually changes the actuator and measured trajectory. Logged-dose replay deliberately bypasses this question.
2. Predeclare regimes, paired seeds, metrics, hard constraint limits, minimum usable coverage and what constitutes a meaningful improvement. Include disturbance and saturation cases. Keep reward weights fixed across regimes. Use continuous operation, training-loop truncation and explicit numerical failures. Dry inventory is a physical outcome. Reject canonical runs with held steps.
3. Populate `ScreeningDesign(vectors, regimes, seeds)` with complete joint vectors. Preserve row identities and order across regimes. Keep correlated fits together. Use `screen_policies` with callbacks returning `RolloutScore(score, failure_code, metrics)`. Pair policies on identical initial conditions and disturbance keys. Ensure positive score differences mean improvement.
4. Report attempted and successful pairs, failures by policy, per-regime deltas, ties, worst constraint excursions and reversing model IDs. `summarize_regime` uses seed-complete rows and ties remain in the denominator. Check common support across regimes before interpreting `has_rank_reversal` or `reversing_models`. Enforce hard limits explicitly even when all metrics are finite.

**Decision** — report robust improvement only within the tested envelope and predeclared gates. A reversal warrants identifying the measurement that distinguishes the competing models. Missing support, numerical failures or unvalidated dynamics that drive the result warrant an inconclusive verdict. Save the exact model rows, policy versions, keys and failure table needed to reproduce it.

## 6. Resolve the H₂S evidence gaps before drawing site conclusions

Read the project's `docs/notes/h2s-evidence-ledger.md` and `docs/experiments/029-h2s-sysid-reidentification/029-diary.md`.
Keep the official r12 score frozen. All four held-out spans miss the ±0.15 median log penetration check. The measured FI0872 diagnostic replay still misses three. After resolving the evidence gaps, evaluate an independent fresh span.
Require a reason for each unavailable check and a pass for every evaluable check before claiming held-out fidelity.

- Obtain raw pH A/B readings, voting logic and calibration logs, caustic assay, the recirculation pump curve and FI0872 scaling and bypass details. Verify the tag basis before converting L/min to m³/h. Observed maxima cannot establish pump capacity.
- Test event-specific transfer against fresh evidence. The 0.9 multiplier was selected using held-out data and leaves the pH residual unexplained. Bracket zero versus trace oxidant in `units/h2s_scrubber/contactor.py` and check ranking sensitivity before changing chemistry.
- For a new study, verify the manifest and coordinate order of `results/029-h2s-sysid-reidentification/refine-r12-budget/near_optimal.npz`, including ORP lag and the inlet CO₂ exogenous input. Preserve joint rows. Check `process_control_baselines/h2s_replay.py` for forced doses before wiring closed-loop control. Leave the historical 029 objective intact.
- The corrected experiment 030 simulation found local rank 2 for 17 coordinates with pH and ORP. Before another long sweep, run a synthetic pilot with fewer estimated coordinates or an independent sensor. Predeclare recovery tolerances and check empirical coverage of nominal 90% intervals across seeds against those criteria.

**Exit check** — report held-out performance by regime and show whether the unresolved mechanisms change the control decision. Keep H₂S rankings exploratory wherever validation is missing.

## M10 — External release

1. Resolve the dry, rain and storm BSM1 redistribution blockers in [DATA.md](../DATA.md). Obtain documented terms or replace the profiles and revalidate the affected benchmarks.
2. Audit dependency licences and notices for Apache-2.0 distribution. Prepare a release version and changelog.
3. Build the distribution and install it in a clean environment outside the monorepo. Import both `process_control` and `process_control_benchmarks` and run a benchmark from the installed wheel.

**Exit check** — no unresolved data rights, complete notices and a reproducible clean-install smoke test.

## Verification for the next handoff

- From `core/`, verify the existing example with `uv run --frozen pytest -q domains/process-control/tests/medium/test_process_control_getting_started.py domains/process-control/tests/small/test_process_control_catalog.py`. Expand to medium conservation, small screening and large screening-guide tests. Run project tests from the project when changing site bindings.
- For a study, follow the monorepo run-experiments skill and [workflow D](../../../docs/workflow.md). Check [experiment identity](../../../docs/experiment-efficiency.md) and [reporting](../../../docs/reading-results.md). Reserve an unused ID, commit the plan under `docs/experiments/NNN-slug/`, define `experiments/NNN_slug.py` and verify durable outputs under project `results/<slug>/`.
- Record revisions, assumptions, failures and supporting evidence in the appropriate decision record or experiment diary. Remove completed items here and identify the next unmet exit check.
