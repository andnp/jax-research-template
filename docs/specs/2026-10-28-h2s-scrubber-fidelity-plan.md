# H₂S Scrubber Model Fidelity Plan

**Date:** 2026-10-28  
**Status:** In progress; control timing, cascade selection, pump delivery, reduced-order injection mixing, OPEX integration, analyzer voting/ranges, named objective profiles, and a conservative reduced-sump material balance are implemented. Plant-specific holdup geometry, explicit return-flow composition, and field-resolution evidence remain open.
**Scope:** Improve the H₂S scrubber benchmark using reusable process-control building blocks, with the target scrubber represented as a plant-specific composition.

## Goal

Improve control-relevant fidelity to the target scrubber while keeping the process-control toolkit reusable. The benchmark should compose generic material-flow units, chemistry, controllers, sensors, and scenarios. Plant-specific tags, calibration values, operating modes, and interlocks belong in the plant composition/profile.

This is a research benchmark plan, not a commitment to a validated digital twin. Unknown plant quantities remain explicit uncertainties until supported by a publicly citable source or measurement.

## Design principles

1. **Compose; do not grow a plant monolith.** Keep `h2s_scrubber.py` as a thin plant/environment assembly. Promote a block when it has a stable, reusable contract; put plant tag maps and tuning in the plant profile.
2. **Separate material, signal, and control boundaries.** Pump RPM, delivered stock flow, measured process flow, controller output, and setpoint are different signals with explicit units and conversions.
3. **Preserve material and charge.** Unit operations exchange typed streams and maintain inventories. Overflow, transfer, dosing, and reaction products are accounted for at their physical boundaries.
4. **Separate physical state from instrumentation.** Sensors add cadence, lag, range, noise, bias, faults, and selection. Controllers consume measurements, not latent truth.
5. **Represent timing explicitly.** Process integration, analyzer sampling, local control, supervisory control, and setpoint holds have separate cadences.
6. **Keep assumptions visible.** Missing gas flow, sump geometry, stock assays, and liquid temperature are parameters or scenario uncertainty, not facts inferred from a good fit.
7. **Add fidelity only when evidence or a control question requires it.** Start with conservative reusable contracts and simple closures; add richer chemistry or geometry when their inputs can be supported.
8. **Validate components before calibration.** Check units, limiting cases, conservation, interlocks, and held-out behavior before fitting model parameters.
9. **Keep source identity out of executable code.** Supply credentials and data-source identifiers at runtime.
10. **Resolve unknowns in evidence order.** Take structure, wiring, and uncertainty bounds from plant documentation first (internal documents included); fall back to first principles where documentation is silent; fit what remains from plant data within those bounds. Executable code never names the plant operator or its internal documents.

## Deviation-to-fix catalogue

This catalogue groups the identified model mismatches with the reusable fixes and evidence gates needed to resolve them.

| Audit item | Current mismatch or uncertainty | Intended reusable fix | Plant-specific configuration / evidence needed | Status |
|---|---|---|---|---|
| 1–2 | Model actions advance every five minutes; plant supervisory actions are every 30 minutes. Operator/AI cascade modes are absent. | Scheduler with sample-and-hold signals; reusable mode selector and cascade controller boundary. | 5-minute process step, 30-minute supervisory cadence, mode values 16/32, operator and AI setpoint tags. | Implemented in the benchmark |
| 3–5 | Gas flow and H₂S defaults are synthetic; fan ΔP loop is absent; recirculation is fixed at 50 m³/h. Gas-flow and FI-0872 units/basis are unverified. | Gas boundary with measured, scheduled, or explicitly synthetic disturbances; compose fan/pressure and recirculation units when data supports them. | Source flow, pressure basis, FI-0872 calibration, fan curve and operating mode. Keep unknowns as scenario parameters. | Plant documentation: blower design 55,220 m³/h; fan ΔP setpoint 2 kPa with VFD speed output (35–50 Hz); recirculation FI-0872 in L/min, median ≈1960 (≈118 m³/h); partial gas-flow metering on the grit-tank branch. Operating gas flow remains a bounded data fit. |
| 6 | The model mixes bleach and caustic in the sump; public evidence does not establish the injection point. | Compose stock streams with recirculation flow through the shared stream mixer before the contactor. | A publicly citable source for the injection connection, stock assays, and temperatures. | Reduced-order manifold implemented; physical routing, assay, and temperature evidence remain open |
| 7 | The earlier benchmark capped pump delivery at 60/80 mL/min equivalent; duty/standby selection is absent. | Reuse the calibrated pump boundary to separate speed from delivered flow; add pump-head selection only when changeover behavior is supported. | Unit-specific pump curves, valid speed range, and changeover/interlock behavior. | A/B pump curves and configured active-device selection implemented; public facility reporting confirms redundant chemical-feed pumps, but unit assignments and automatic changeover logic remain unverified |
| 8 | Reported caustic cost inputs conflict across profiles. | Keep the hourly OPEX rate separate from interval cost and integrate it by process-step duration. | Reconcile the rate using a release-approved source and unit calculation; keep it configurable. | Cost provenance remains open; the existing configurable default is retained. |
| 9 | Makeup output is treated as flow and reused as its own PV; plant measures flow and drives valve position. | Flow controller, valve actuator, and measured-flow signal as separate composable components. | FI-0887 range/units, FV-3734 characteristic, supply pressure, and 695/600 mm valve hysteresis. | Flow/position boundary and 695/600 mm hysteresis implemented; hysteresis stays inactive until an explicit level geometry is configured; plant characteristic and pressure calibration open |
| 10–11 | Sump volume is assumed to be 1–10 m³ with nominal volume 10 m³; soft drainage/clipping did not represent continuous overflow. Plant level is in mm and level-volume/weir geometry is unknown. | Variable-volume inventory holdup, explicit level-volume relation, continuous overflow/weir, and conservative discharged material ledger. | LI-3734 calibration, sump geometry, overflow elevation/curve, effluent destination. Do not infer geometry from level thresholds. | Plant documentation: sump integral to a 2.896 m Ø tower (≈6.59 m² footprint, ≈4.6 m³ over the 0–700 mm span, derived); normal level ≈595 mm; overflow via a 75 mm line. Overflow elevation is unstated and is fitted from level data within that span. Return-flow composition remains open |
| 12 | Reduced oxidant/alkalinity/sulfide states omit full aqueous basis, carbonate/CO₂, and an explicitly selected sulfur product pathway. | Reusable species registry, reaction records, independent transported basis, speciation/charge closure, and stock recipes. | Chemical assays, gas CO₂ basis, makeup-water composition, product/solid measurements. | Bleach 16%. Caustic strength conflicts across sources (20%, 25%, 50%), so it is bounded to 20–50% and fitted to caustic demand. Makeup chemistry, CO₂, and sulfur products remain open. Generic chemistry primitives are implemented. |
| 13 | Contactor uses an NTU-style reduced closure with assumed flow references and no verified packing geometry. | Reusable gas-liquid column with conservative interphase transfer and pluggable film/packing closures. | Tower dimensions, packing, pressure, gas/liquid flow, temperature, and transfer validation. | Public filing describes plastic media but not its type or dimensions; reduced gas-film closure is implemented, while plant transfer validation remains open. |
| 14 | Startup permissives, pump/fan trips, level interlocks, mist-eliminator flush, and effluent pumping are incomplete or absent. | Reusable interlock/state-machine and auxiliary-flow components, composed only where documented. | Local permissive/trip rules, reset behavior, thresholds, timing, flush schedule, and effluent logic. | Plant documentation: recirculation starts 11 s after the fan and stops on low level or low flow; dosing stops when recirculation or fan is off; duty/standby is operator-selected with vendor fail-over. Flush schedule remains open. |
| 15 | One synthetic pH/ORP path and direct H₂S values omit analyzer redundancy, voting, and range handling; exact-repeat screening does not establish fault cause. AI0879C is derived from inlet/outlet analyzers. | Independent lagged/noisy probes and selectable average/min/max voting feed the controller; derived measurements stay marked as dependent. | Publicly citable analyzer wiring, update cadence, voting/fault policy, and labeled quality periods. | pH/ORP voting plus configured AI0879A/B range clipping and dependent efficiency calculation implemented. Offline flatline exclusion remains a screening heuristic; public 2019 daily pH/ORP data does not establish analyzer cadence or fault labels. |
| 16 | Gas intake temperature is available in replay, but sump liquid temperature is unmeasured and must not be silently equated with it. | Separate gas and liquid thermal signals/states; configurable thermal closure for unmeasured liquid temperature. | TI-0880 location/range; liquid temperature measurement or bounded uncertainty. | Replay and synthetic gas temperatures are explicit and independent of the sump thermal state; synthetic gas temperature is an assumption, and liquid temperature remains unmeasured |
| 17 | The model’s 85% ARC target and 1 ppm outlet limit coexist with a deployment goal above 90% and a legacy 95% profile. | Named objective profiles and unit-aware reward components. | Keep each threshold tied to its source and distinguish targets from reported outcomes. | A public case study reports a ≥90% target and 90.2% median efficiency in 2025; the legacy 95% profile remains an unverified benchmark scenario |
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
| 5 | `fix(process-control): reconcile scrubber operating cost` | Finalize the dated, unit-aware cost table. | A release-approved source, pump identity, price date, unit conversion, and source calculation. |
| 6 | `feat(process-control): calibrate scrubber transfer profile` | Replace illustrative contactor references with a documented plant profile and held-out checks. | Packing dimensions/type, pressure, gas-flow basis, recirculation measurements, and independent transfer validation. |
| 7 | `test(process-control-baselines): validate multiseason scrubber model` | Revalidate Experiment 015’s screened segments and write a durable calibration/validation diary. | All structural gates above resolved or explicitly bounded, component checks passing, and the current calibration report schema. |

## Checklist

- [x] Complete the source/model deviation audit and collect the current evidence map.
- [x] Write this plan and the reusable design principles.
- [x] Integrate the OPEX rate over each process-step duration.
- [x] Compose redundant pH/ORP analyzer signals with selectable average/min/max voting.
- [x] Add generic chemistry, fast-closure, variable-holdup, event, and phase-aware resolution foundations.
- [ ] Resolve the caustic OPEX coefficient conflict using a release-approved source.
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
- [x] Add named ARC, deployment, and historical objective profiles with source notes; the public source supports the 90% deployment target.
- [x] Keep synthetic gas temperature explicit and separate from the unmeasured sump temperature.
- [x] Run focused core scrubber/holdup and project H₂S tests (120 core tests, 42 project tests).
- [x] Remove customer names, embedded credentials, and fixed private-source identifiers from executable H₂S project code.
- [ ] Validate component behavior against independent physical evidence before starting Experiment 015 fitting.

## Source documents

### Verification update — 2026-10-29

The focused core scrubber, sump, contactor, hysteresis, and holdup suites passed (120 tests). The project H₂S calibration, equilibrium, generalization, and real-data suites passed (42 tests). The equilibrium test now treats constant dosing as open-loop and allows pH above the setpoint window, consistent with the model's configured pH headroom.

### Public evidence update — 2026-10-29

- A City of Edmonton public filing describes four wet scrubbers, the fermenter scrubber's service, upward foul-air flow through plastic media, and 16% sodium hypochlorite / 50% sodium hydroxide solutions. It does not give Scrubber 4 dimensions, packing type, flow, pressure, chemistry assay basis, or interlock behavior.
- The public 2019 annual report publishes historical daily pH/ORP averages for the Fermenter Scrubber. It does not establish analyzer cadence or fault labels.
- A public deployment case study states a ≥90% removal target and reports a 90.2% median for 2025. These are published operating outcomes, not independent process-model validation.
- A City of Edmonton bylaw sets a 96% annual scrubber-uptime minimum and counts an hour as operating only when the blower, chemical feed, and recirculation systems are operating. This defines a public availability metric, not local startup or trip logic.
- A public facility progress report states that redundant chemical-feed pumps and instrumentation were added in 2018. It does not identify unit-specific assignments, pump curves, or changeover logic.

- [City of Edmonton, 2022–2024 PBR Wastewater Treatment Application](https://www.edmonton.ca/public-files/assets/document?path=PDF%2F2022-2024-PBR-Wastewater-Treatment-Application.pdf)
- [2019 Gold Bar Wastewater Treatment Annual Report](https://www-web2.epcor.com/content/dam/epcor/documents/water-quality-reports/2019_edmonton_wastewater-quality_annual-report.pdf)
- [Public scrubber deployment case study](https://rlcore.ai/customers/epcor-gold-bar-wastewater-treatment-plant)
- [City of Edmonton Wastewater Services Bylaw No. 20865](https://www.edmonton.ca/sites/default/files/public-files/BL20865.pdf?cb=1744555601)
- [2017–2019 wastewater performance-based rate progress reports](https://www.edmonton.ca/sites/default/files/public-files/assets/PDF/AppendixE-2017-2019-PBR-Progress-Reports.pdf)
The public sources reviewed here do not provide dimensions, sump geometry, a verified gas-flow basis, recirculation units, or chemical stock assays. Under principle 10 these come next from internal plant documentation, then first principles, then bounded fits to plant data.
