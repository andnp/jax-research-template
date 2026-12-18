# Process-control invariant coverage

Initial audit of core `6448cbb1` on 2026-12-17, updated for the three-family acceptance checks. Read alongside the [product contract](../SPEC.md).
The strongest evidence is local. Require separate evidence for a coupled plant, a controller intervention and a site claim.
Test stems below expand to `tests/{small,medium,large}/test_process_control_<stem>.py`.
**Independent** means an analytic result, external reference or separately computed invariant.
**Behavior** means an observed response or execution check. **Structural** means a declaration or wiring check.
The final column proposes missing evidence. Absence here means unverified in this audit.

## Physical models and solver

| Surface | Evidence found | Next acceptance check |
|---|---|---|
| Streams, mixing, splitting, field graph | Independent liquid mass and gas molar mixing in `streams`. Structural phase, schema, cycle and routing checks in `flowsheet`, plus analytic recycle equilibrium. | Split at both extremes and recombine. Close each species through a changing recycle. Reject a true instantaneous loop. |
| Hydraulics, storage, CSTRs | Independent exponential response and held input in `flowsheet`, wet-floor delivery and capacity in `guarded_advance`, tracer in `spill_accounting`. | Distinguish a stage-dependent head law from sampled pump flow. Test starvation and refill across interacting inventories. |
| RK integration, events and ledgers | Independent cubic quadrature in `ledger`, piecewise overflow in `guarded_advance`. Mixed retry lanes in `integration_vmap`. | Exercise rejected segments, projection terms and interval totals together under batching. Require unchanged totals with substep capture. |
| Speciation, reaction networks and rate laws | Independent charge balance, family totals and analytic roots in `speciation`. Registry constraints in `chemistry_registry`, limiting rates in `rate_laws`. | Perturb one stoichiometric coefficient and require a named elemental or charge residual. Include external doses and sinks. |
| Gas transfer, exchange, fluids and temperature | Limiting film behavior in `gas_liquid_contactor`, Henry reference in `asmg1_gas_exchange`, property tests including `water_density`. | Integrate equal and opposite molar exchange across both inventories. Include gas exhaust and test temperature changes. |
| ASM1, ASM2d, ASMG1, oxygen and uptake | Independent COD/N checks in `reactive_cstr`, N/P in `asm2d`, composition checks in `asmg1_continuity`. | Carry declared elemental bases through reactions, aeration, wasting and settling. Keep COD and mass distinct. |
| Clarification, solids and membrane operations | Component balances in `layered_settler`, split behavior in `ideal_clarifier`, backwash and fouling in `membrane`. | Account for retained solids, filtrate, reject, backwash and cleaning over mode changes. |
| Chlorine, coagulation, phosphate, stock and stoichiometric dosing | Local response and conversion tests in `chlorine_demand_source`, `stocks`, `iron_phosphate` and `stoichiometric_dose`. | Trace realized dose through dissolved, reacted and removed material. Verify a missed conversion fails. |

## Control and data

| Surface | Evidence found | Next acceptance check |
|---|---|---|
| Instruments, controllers, actuator adapters | Behavior in `instrumentation_adapters` includes analyzer hold, manual PID and sensor range. `ramp_limited` and `metering_pump` exercise actuation. | Perturb one command, check the first affected physical and measured samples. Change only sensor delay and noise in open loop. Include saturation and recovery. |
| Feeds, scenarios, scheduling and disturbances | Statistical pulse rates, overlap, slot overflow and batched keys in `disturbance_generator`. | Repeat paired disturbances across policy alternatives and check recurrence past the original horizon. |
| Catalog, bindings and historian | Structural named membership in `catalog`, units, gaps and mappings in `historian_loading` and `historian_mapping`. `getting_started` exercises point and bucket replay. | Trace one independently computed row from engineering tag to delivered transfer. Reject ambiguous units and missing terminal samples. |
| Identification, uncertainty and estimation | `sysid_fidelity` checks alignment. `estimation` covers filter behavior. A replay score alone cannot demonstrate observability. | Freeze ordered fit coordinates, perturb one leaf, evaluate on unseen excitation and test empirical coverage against synthetic truth. |
| Compliance, economics, screening | Sampling windows in `composite_sample` and `rolling_average`, energy in `bsm1_energy`, paired outcomes in `policy_screening`. | Recompute costs and permit exceedances independently across boundaries. Preserve unsafe outcomes even when aggregate return improves. |

## Benchmark evidence

`benchmark_contracts` checks registry interfaces. `benchmark_validation` checks synthetic entries at reset and one midpoint action. Neither establishes physical closure over time. Execution evidence below is the strongest inspected example per family, not a claim that other execution modes fail.

| Family | Physical or behavioral evidence | Execution example (test stem) | Next independent check |
|---|---|---|---|
| Equalization | Delivered decision volumes across starvation, refill and spill | `equalization_balance` | Force a hold after partial progress |
| pH neutralization | Carbon and strong charge with zero and active NaOH dosing | Matched starts in `synthetic_conservation` | Perturb sensor lag at fixed realized dose |
| Chlorine | Supervisory residual response, trace parity | JIT, vmap, scan in `chlorine_environment` | Close dose, demand, decay and effluent chlorine |
| Drinking water | Chemical totals and train behavior | `benchmarks_drinking_water_train_model` | Close water, coagulant and chlorine across stages |
| Dewatering | Water, TSS and polymer use during spill at constant feed | `dewatering_balance` | Integrate cake and filtrate under changing TSS |
| Reject water | Surge violates limit | JIT, vmap, scan in `reject_water_environment` | Close water and ammonium during surge and recovery |
| Membrane fouling | Flux, backwash, cleaning | `benchmarks_membrane_fouling_model` | Close water recovery and solids across a cleaning cycle |
| Anaerobic digester | Realized feed and analyzer noise | Bound step in `benchmarks_anaerobic_digester` | Reconcile liquid COD, gas, solids and accumulation |
| Combined N/P | Recycle routing and tradeoff | Compiled rollout in `benchmarks_combined_np` | Close external N/P and isolate each internal recycle |
| BSM1 | Published target checks | `bsm1_benchmark_rollouts` | Verify component balances across weather transitions |
| BSM1 AvN | Reference and controller checks | Batched weather in `benchmarks_bsm1_avn` | Verify actuator authority and carbon/N balances |
| H₂S scrubber | Below-crest water, sulfur, chlorine, sodium and pump response | JIT in `benchmarks_h2s_scrubber` | Combine overflow, evaporation and gas/liquid transfers |

## Recommended shared work

1. Define one registry-driven test protocol with family-specific quantities, signed boundaries, reaction terms, tolerances and independently calculated expectations. Report missing evidence explicitly. Extend the first three cases to other families with independent physical expectations.
2. Reuse [accepted transfer integration](../src/process_control/ledger.py). The [liquid helper](../src/process_control/conservation/transfers.py) requires kg/m³ and [balance check](../src/process_control/conservation/balance.py) takes scalar traces. Equalization now integrates outlet and overflow volumes with the liquid helper. The acceptance tests apply the balance check to explicit boundaries. Existing bespoke ledgers remain useful. Extend to declared molar, elemental and proxy bases before broad adoption. Never sum unlike bases.
3. Extend the [paired command test](../tests/medium/test_process_control_action_authority.py) beyond equalization, pH and dewatering. Compile a batched scan with identical initial states and disturbance keys. Perturb a command in one lane. Check realized action, physical response and first changed observation. Repeat open loop with sensor delay only. Force one failing lane, verify hold and recovery, and ensure its neighbor is unchanged.
4. Require a negative control for each independent balance. Omit spill, reverse a source, or shift a command by one row. A suite that accepts the corrupted case cannot qualify a model. Report numerical health, physical closure and site fidelity separately.

Only after these checks work across different families should the next blind authoring comparison use them as common gates.
