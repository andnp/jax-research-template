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
