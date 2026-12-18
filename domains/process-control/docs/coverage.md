# Process-control invariant coverage

Audit of core `6448cbb1` on 2026-12-17. Read alongside the [product contract](../SPEC.md).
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
