# Process-control policy screening

Policy screening evaluates controller alternatives across empirical model uncertainty.

- Keep each fitted parameter vector intact. Cross vectors with named operating regimes and
  deterministic disturbance seeds.
- For each vector, regime, and seed, run both policies with identical plant and scenario keys.
- Record raw per-seed returns, constraint metrics, replay status, and nonfinite or failed rows.
- Higher scores are better only after applying the benchmark's declared objective direction.
- A failed or nonfinite rollout is invalid. It cannot win or tie, and invalid pairs remain
  visible in the report with their failure reason.
- Report valid pair counts for every regime, plus seed-matched mean deltas only over complete
  pairs. Also report the fraction of wins, worst delta, mean delta, and invalid counts.
- Report rank reversals across models within a regime and across regimes for the same model.
- Preserve the model-vector and regime identifiers used for every aggregate.

The report describes evidence for the tested model ensemble and operating regimes. It makes no
claim that a policy transfers to an untested plant, regime, disturbance, or equipment condition.

## Proposed decision rules

Pair each [qualified testbed](../../domains/process-control/SPEC.md) with its validation report.
Freeze observation timing, action scaling, initial conditions, horizon, hard limits, minimum
coverage and meaningful improvement before comparing policies. Verify actuator authority.
Use identical disturbance keys and compare seed-complete model rows common to all regimes.

Report attempted and usable pairs, failures, ties, worst constraint excursions and reversing
model IDs. A hard-limit breach is a policy outcome. Retain it and disqualify the violating
policy from a robust improvement claim even when its average return wins. Insufficient
support or dependence on unvalidated dynamics makes the verdict inconclusive. For a reversal,
identify the next measurement that could distinguish the competing models.
