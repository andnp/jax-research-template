# EPCOR Scrubber 4 Model Fidelity Plan

**Date:** 2026-10-28  
**Status:** In progress; control timing, cascade selection, pump delivery, reduced-order injection mixing, OPEX integration, analyzer voting/ranges, named objective profiles, and a conservative reduced-sump material balance are implemented. Plant-specific holdup geometry, explicit return-flow composition, and field-resolution evidence remain open.
**Scope:** Improve the H₂S scrubber benchmark using reusable process-control building blocks, with EPCOR Scrubber 4 represented as a plant-specific composition.

## Goal

Improve control-relevant fidelity to Scrubber 4 while keeping the process-control toolkit reusable. The benchmark should compose generic material-flow units, chemistry, controllers, sensors, and scenarios. EPCOR-specific tags, calibration values, operating modes, and interlocks belong in the Scrubber 4 composition/profile.

This is a research benchmark plan, not a commitment to a validated digital twin. Unknown plant quantities remain explicit uncertainties until supported by a drawing, measurement, or operator source.

## Design principles

1. **Compose; do not grow a plant monolith.** Keep `h2s_scrubber.py` as a thin plant/environment assembly. Promote a block when it has a stable, reusable contract; put EPCOR tag maps and tuning in the plant profile.
2. **Separate material, signal, and control boundaries.** Pump RPM, delivered stock flow, measured process flow, controller output, and setpoint are different signals with explicit units and conversions.
3. **Preserve material and charge.** Unit operations exchange typed streams and maintain inventories. Overflow, transfer, dosing, and reaction products are accounted for at their physical boundaries.
4. **Separate physical state from instrumentation.** Sensors add cadence, lag, range, noise, bias, faults, and selection. Controllers consume measurements, not latent truth.
5. **Represent timing explicitly.** Process integration, analyzer sampling, local control, supervisory control, and setpoint holds have separate cadences.
6. **Keep assumptions visible.** Missing gas flow, sump geometry, stock assays, and liquid temperature are parameters or scenario uncertainty, not facts inferred from a good fit.
7. **Add fidelity only when evidence or a control question requires it.** Start with conservative reusable contracts and simple closures; add richer chemistry or geometry when their inputs can be supported.
8. **Validate components before calibration.** Check units, limiting cases, conservation, interlocks, and held-out behavior before fitting model parameters.

## Deviation-to-fix catalogue

Audit numbers below refer to the prior 18-item review. The user-provided P&ID example is illustrative and explicitly says its routing is typical practice; it is not treated as construction evidence.

| Audit item | Current mismatch or uncertainty | Intended reusable fix | EPCOR-specific configuration / evidence needed | Status |
|---|---|---|---|---|
| 1–2 | Model actions advance every five minutes; plant supervisory actions are every 30 minutes. Operator/AI cascade modes are absent. | Scheduler with sample-and-hold signals; reusable mode selector and cascade controller boundary. | 5-minute process step, 30-minute supervisory cadence, mode values 16/32, operator and AI setpoint tags. | Implemented in the benchmark |
| 3–5 | Gas flow and H₂S defaults are synthetic; fan ΔP loop is absent; recirculation is fixed at 50 m³/h. Gas-flow and FI-0872 units/basis are unverified. | Gas boundary with measured, scheduled, or explicitly synthetic disturbances; compose fan/pressure and recirculation units when data supports them. | Source flow, pressure basis, FI-0872 calibration, fan curve and operating mode. Keep unknowns as scenario parameters. | Evidence-gated |
| 6 | The earlier model sent bleach and caustic directly to the sump; the plant narrative places both in recirculation-pump discharge upstream of the tower. | Compose stock streams with recirculation flow through the shared stream mixer before the contactor. | Pump discharge connection is documented; actual stock assays and stock temperatures remain uncertain. | Reduced-order manifold implemented; assay and temperature evidence open |
| 7 | The earlier benchmark capped pump delivery at 60/80 mL/min equivalent; duty/standby selection is absent. | Reuse the calibrated pump boundary to separate speed from delivered flow; add pump-head selection only when changeover behavior is supported. | Duty and standby pump curves, valid speed range, changeover/interlock behavior. | A/B pump curves and configured active-device selection implemented; automatic changeover and failure logic remain open |
| 8 | The caustic coefficient conflicts across sources (0.4536 vs. 0.5455 $/h/RPM). The deployed profile uses 0.4536; the shared EPCOR problem specification and generated tags use 0.5455. | Keep the hourly OPEX rate separate from interval cost and integrate it by process-step duration. | Resolve the authoritative price, date, pump identity, and source calculation. Keep the deployed coefficient configurable until then. | Interval integration implemented; coefficient provenance open |
| 9 | Makeup output is treated as flow and reused as its own PV; plant measures flow and drives valve position. | Flow controller, valve actuator, and measured-flow signal as separate composable components. | FI-0887 range/units, FV-3734 characteristic, supply pressure, and 695/600 mm valve hysteresis. | Flow/position boundary and 695/600 mm hysteresis implemented; hysteresis stays inactive until an explicit level geometry is configured; plant characteristic and pressure calibration open |
| 10–11 | Sump volume is assumed to be 1–10 m³ with nominal volume 10 m³; soft drainage/clipping did not represent continuous overflow. Plant level is in mm and level-volume/weir geometry is unknown. | Variable-volume inventory holdup, explicit level-volume relation, continuous overflow/weir, and conservative discharged material ledger. | LI-3734 calibration, sump geometry, overflow elevation/curve, effluent destination. Do not infer geometry from level thresholds. | Shared inventory balance now drives a configurable capacity-overflow boundary and reports discharged volume; full return-flow/holdup composition and plant geometry remain open |
| 12 | Reduced oxidant/alkalinity/sulfide states omit full aqueous basis, carbonate/CO₂, and an explicitly selected sulfur product pathway. | Reusable species registry, reaction records, independent transported basis, speciation/charge closure, and stock recipes. | Chemical assays, gas CO₂ basis, makeup-water composition, product/solid measurements. | Generic species, reaction, speciation, and fast-closure primitives implemented; Scrubber 4 chemistry and measurements open |
| 13 | Contactor uses an NTU-style reduced closure with assumed flow references and no verified packing geometry. | Reusable gas-liquid column with conservative interphase transfer and pluggable film/packing closures. | Tower dimensions, packing, pressure, gas/liquid flow, temperature, and transfer validation. | Reduced gas-film closure implemented; packing geometry and plant transfer validation open |
| 14 | Startup permissives, pump/fan trips, level interlocks, mist-eliminator flush, and effluent pumping are incomplete or absent. | Reusable interlock/state-machine and auxiliary-flow components, composed only where documented. | Narrative-confirmed permissives, thresholds, delays, flush schedule, and effluent logic. | Planned |
| 15 | One synthetic pH/ORP path and direct H₂S values omit analyzer redundancy, voting, range handling, and known data faults. AI0879C is derived from inlet/outlet analyzers. | Independent lagged/noisy probes and selectable average/min/max voting feed the controller; derived measurements stay marked as dependent. | Analyzer mapping and voting policy are supported by operator Q&A; ranges, cadence, fault/flatline evidence, and H₂S analyzer quality remain open. | pH/ORP voting plus configured AI0879A/B range clipping and dependent efficiency calculation implemented; lag, cadence, and fault/flatline behavior remain open |
| 16 | Gas intake temperature is available in replay, but sump liquid temperature is unmeasured and must not be silently equated with it. | Separate gas and liquid thermal signals/states; configurable thermal closure for unmeasured liquid temperature. | TI-0880 location/range; liquid temperature measurement or bounded uncertainty. | Replay and synthetic gas temperatures are explicit and independent of the sump thermal state; synthetic gas temperature is an assumption, and liquid temperature remains unmeasured |
| 17 | The model’s 85% ARC target and 1 ppm outlet limit coexist with other deployment goals (>90% or 95%). | Named objective profiles and unit-aware reward components. | Source/version for each objective and whether it is a plant target, deployment goal, or case-study result. | Named 85%, 90%, and historical 95% objective profiles implemented with distinct provenance notes; primary deployment-source reconciliation remains open |
| 18 | The observed ~73% default-condition efficiency result is sometimes described as a global cap. | Test attainable efficiency across explicit conditions; keep efficiency as an outcome, not a clipping parameter. | Validate against seasonal held-out data and independent operating periods. | No global removal cap; attainable-efficiency checks implemented, seasonal validation open |

## Implementation sequence

The sequence is dependency-driven. Do not start multiseason calibration until the physical and unit-boundary work is ready.

1. **Evidence and unit contract:** Resolve known source conflicts (especially caustic cost), document unresolved quantities, and define typed signal units and source provenance.
2. **Control timing and actuator boundaries:** Add multi-rate sample/hold and mode semantics; separate pump RPM, delivered chemical flow, makeup flow PV, and valve position.
3. **Plant topology and conservative hydraulics:** Compose sump → recirculation pump → stock manifold → tower → sump. Add variable-volume holdup and actual overflow accounting; keep level-volume mapping explicit.
4. **Chemistry and transfer:** Follow the process-physics dependency plan: chemistry primitives (A), phase-aware fields (C), basis binding (B), holdup/manifold and guarded integration (D), then carbonate/CO₂ (F).
5. **Instrumentation and operations:** Compose analyzer profiles, faults, mode logic, interlocks, and auxiliary flows from documented values.
6. **Calibration:** Update the Scrubber 4 composition and fit only after component checks pass. Use Experiment 015’s screened segments, chronological validation, and locked months; preserve Experiment 009 as a historical baseline.

## Remaining commit sequence

Each row is a separate reviewable commit. The implementation may split a row further if it remains independently valid; evidence gates are not replaced by fitted assumptions.

| Order | Proposed commit | Scope | Required gate |
|---:|---|---|---|
| 1 | `feat(process-control): compose scrubber return holdup` | Connect sump, recirculation return, manifold, contactor, and effluent through shared streams and variable holdup. | Level-volume relation, overflow/weir curve, return-flow boundary, and effluent destination. |
| 2 | `feat(process-control): model scrubber startup interlocks` | Compose fan/recirculation permissives, low-level trip, dosing permissives, and documented auxiliary flows. | Trip reset/restart rules, timing, thresholds, flush schedule, and fan/recirculation operating data. |
| 3 | `feat(process-control): add scrubber aqueous chemistry` | Replace proxy alkalinity/oxidant/sulfide state with declared transported totals, stock recipes, carbonate/CO₂ closure, and reaction pathways. | Stock assays and strengths, makeup-water composition, CO₂ basis, and supported sulfur products. |
| 4 | `feat(process-control): model scrubber analyzer quality` | Add H₂S analyzer cadence, lag, stale/flatline handling, and quality-aware derived efficiency. | Verified update cadence, fault rules, and labeled fault periods; retain current range boundaries meanwhile. |
| 5 | `fix(process-control): reconcile scrubber operating cost` | Resolve the caustic coefficient conflict and finalize the dated, unit-aware cost table. | Authoritative pump identity, price date, unit conversion, and source calculation. |
| 6 | `feat(process-control): calibrate scrubber transfer profile` | Replace illustrative contactor references with a documented plant profile and held-out checks. | Packing dimensions/type, pressure, gas-flow basis, recirculation measurements, and independent transfer validation. |
| 7 | `test(process-control-baselines): validate multiseason scrubber model` | Revalidate Experiment 015’s screened segments and write a durable calibration/validation diary. | All structural gates above resolved or explicitly bounded, component checks passing, and the current calibration report schema. |

## Checklist

- [x] Complete the source/model deviation audit and collect the current evidence map.
- [x] Write this plan and the reusable design principles.
- [x] Integrate the OPEX rate over each process-step duration.
- [x] Compose redundant pH/ORP analyzer signals with selectable average/min/max voting.
- [x] Add generic chemistry, fast-closure, variable-holdup, event, and phase-aware resolution foundations.
- [ ] Resolve the caustic OPEX coefficient conflict and finalize the source/unit table.
- [x] Add and check the reusable sample-hold scheduler primitive.
- [x] Apply a 30-minute sample/hold cadence to H₂S supervisory actions.
- [x] Add operator/AI cascade selection for each scrubber setpoint loop.
- [x] Compose H₂S dosing through the reusable calibrated pump boundary.
- [x] Model A/B pump curves and configured active-device selection through the calibrated flow boundary.
- [ ] Model automatic duty/standby changeover from documented failure and reset behavior.
- [x] Separate makeup setpoint, valve position, and flow PV through the calibrated flow-actuator boundary.
- [x] Add the documented makeup-valve close/reopen hysteresis behind explicit level geometry.
- [ ] Calibrate the FV-3734 characteristic and supply-pressure response from plant evidence.
- [x] Replace soft sump drainage with a conservative capacity-overflow material balance and discharged-volume accounting.
- [ ] Compose the return-flow loop through reusable variable holdup with supported level-volume and overflow geometry.
- [x] Compose the reduced-order injection manifold before the contactor.
- [ ] Add analyzer ranges/faults, supported chemistry, and interlock fidelity.
- [x] Apply AI0879A/B configured ranges and derive efficiency from the clipped measurements.
- [x] Add named ARC, deployment, and historical objective profiles with source notes.
- [x] Keep synthetic gas temperature explicit and separate from the unmeasured sump temperature.
- [ ] Revalidate component behavior before starting Experiment 015 fitting.

## Source documents

- [Process-control toolkit architecture](../design/2026-05-16-process-control-modeling-toolkit.md)
- [H₂S benchmark concept](../design/2026-05-16-process-control-modeling-toolkit/h2s-scrubber-benchmark-concept.md)
- [Physics review and source coverage](2026-10-10-process-control-physics/01-physics-review.md)
- [Scrubber liquid chemistry design](2026-10-10-process-control-physics/06-scrubber-liquid-chemistry.md)
- [Holdup, fast closure, and injection manifold design](2026-10-10-process-control-physics/07-holdup-fast-closure-manifold.md)
- [Experiment 015 plan](../../../projects/process-control-baselines/docs/experiments/015-h2s-multiseason-calibration/015-plan.md)
- [Experiment 015 diary](../../../projects/process-control-baselines/docs/experiments/015-h2s-multiseason-calibration/015-diary.md)
- Drive: [GB-PCA-NAR-ODR-001.doc](https://docs.google.com/document/d/1KkdNWzyqDohazWkZvpT0MSjVhHbjA9ml/edit)
- Drive: [H₂S Scrubber #4 operator Q&A](https://docs.google.com/document/d/1su1UlIlplmaod9nvXoGdBnUoHrw4Jos4qc8FVo3rcBs/edit)
- Drive: [EPCOR problem specification](https://docs.google.com/document/d/1G5r_gBx1zCe4hbxvyDfQZ7xLPc8UyE9Szrupw11C0N0/edit), which states the $/h objective using a caustic coefficient of 0.5455.
- Deployed source: [scrubber4.yaml](</home/andy/Projects/rlcore/monorepo/projects/epcor_scrubber/configs/scrubber4.yaml:158>) uses 0.4536; [generated_tags.yaml](</home/andy/Projects/rlcore/monorepo/projects/epcor_scrubber/generated_tags.yaml:96>) uses 0.5455.

The actual P&ID-ODR-400, sump geometry, verified gas-flow basis, FI-0872 units, and chemical stock assays were not available during this audit. Treat related parameters as unknown, not drawing-verified values.
