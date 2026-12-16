# ADR 006: Process control step performance

## Status

Accepted (B3, 2026-12-16)

## Context

The M5b throughput gate is 3× each benchmark's recorded legacy rate at both 4 and 256 lanes. The environment step includes integration, model reporting, sensors, reset handling, reward, and observation assembly. STEP17's validated decomposition measured at 256 lanes (floor-subtracted instructions per lane-step) found that the environment residual was 1,460 for membrane, 1,228 for drinking water, and 5,624 for dewatering. Model work after integration was 5,060, 11,905, and 6,734 respectively; integration advance was 4,143, 2,751, and 1,439. These boundaries are not additive ablations, but they locate the remaining work outside the RK stage guard as well as inside it.

STEP16 corrected the trace harness to carry event context with state. Its corrected raw count was 4,456 instructions/lane-call, versus 13,364 with stale context. STEP6–15 repeated-advance measurements used stale context and are invalid for performance conclusions; they are excluded here. STEP17's complete environment scan agreed with the accepted long rollout within 0.08–2.09%.

## Alternatives measured

The STEP21 full-environment figures are raw `instructions:u` per lane-step, using 10,000 midpoint steps, full environment state, per-lane/per-step keys, `NPROC=1`, and the same compiled harness. These are diagnostic counts, not env-steps/s throughput.

| Benchmark | Lanes | Baseline | B1 | B2 | B3 | A |
|---|---:|---:|---:|---:|---:|---:|
| Drinking water | 4 | 61,034 | 59,364 | 61,020 | 56,313 | 53,261 |
| Drinking water | 256 | 16,043 | 15,359 | 16,042 | 12,337 | 12,144 |
| Dewatering | 4 | 39,685 | 39,510 | 39,592 | 39,389 | 38,966 |
| Dewatering | 256 | 13,958 | 13,875 | 13,899 | 13,804 | 13,615 |
| Membrane | 4 | 43,577 | 38,918 | 43,521 | 37,740 | 34,368 |
| Membrane | 256 | 10,821 | 6,310 | 10,820 | 5,880 | 5,753 |

| Option | Behavior and measured effect | Assessment |
|---|---|---|
| Baseline | Sanitizes each RK stage and evaluates stage state policies, finite-RHS checks, and validity diagnostics. | Preserves intermediate-stage guards, with higher measured cost. |
| B1 | Removes per-stage finite-RHS flags; keeps stage sanitization, unit policy checks, and validity diagnostics. | Smaller gain; nonfinite derivative rejection can move to the endpoint. |
| B2 | Removes stage sanitization; keeps all stage checks and validity diagnostics. | Negligible gain; raw invalid values can reach formulas on a rejected stage. |
| B3 | Removes stage sanitization and finite-only stage checks; retains domain-policy and validity checks. | 45.7% fewer membrane instructions at 256 lanes and 23.1% fewer drinking-water instructions; dewatering improves 1.1%. |
| A | Removes stage sanitization and all stage checks. | Faster than B3 in membrane/drinking water, but allows a finite intermediate state to leave its declared domain even when the accepted endpoint passes. Rejected by the chosen guarantee. |

The B3 toy with `x ≥ 0`, `dx/dt = -4x`, `x(0)=1`, and `dt=1` rejects the invalid full-size trial, retries five times, and ends at `x=0.020221982`. B3 therefore preserves hard domain rejection at RK stages. A accepts the same trial at `x=5` with no retry. B3 does change where finite-state and nonfinite-derivative failures are detected: whole-state finiteness and derivative contamination are caught at trial endpoints, not as stage finite flags. Validity diagnostics and domain flags remain checked at every stage. Event/initial/endpoint checks remain full checks.

The four STEP21 standard traces were bitwise equal for baseline and B3: membrane midpoint (200×4), membrane backwash/CIP (1,200×1; six transitions and 56 locator iterations), drinking-water midpoint (200×4), and dewatering midpoint (200×4). This establishes parity only for those traces. During STEP22, a concurrent committed change switched dewatering's integrator from Euler to RK4 after the pre-change archive was taken. The initially observed dewatering mismatch was therefore not a B3-only comparison. A fresh 200×4 midpoint run against an archive of the exact current HEAD passed bitwise across all 153 leaves for B3.

## Production throughput check

The canonical harness ran 600 steps with three timed repeats, `NPROC=1`, and cores 16–19. Baseline source was archived from `e6516b03` immediately before the B3 diff; both sides used the committed dewatering RK4 configuration and the same per-lane/per-step keys. Rates are environment steps per second. The last column is B3 as a share of the 3× legacy gate (100% passes).

| Benchmark | Lanes | HEAD baseline | B3 production | B3 / baseline | B3 / 3× legacy gate |
|---|---:|---:|---:|---:|---:|
| Drinking water | 4 | 430,314 | 586,707 | 1.36× | 39.5% |
| Drinking water | 256 | 810,927 | 1,267,495 | 1.56× | 17.1% |
| Dewatering | 4 | 729,024 | 738,955 | 1.01× | 68.2% |
| Dewatering | 256 | 1,004,637 | 1,074,643 | 1.07× | 17.6% |
| Membrane | 4 | 807,865 | 1,223,339 | 1.51× | 58.2% |
| Membrane | 256 | 1,231,976 | 1,908,473 | 1.55× | 19.3% |
| H₂S scrubber | 4 | 2,253 | 2,272 | 1.01× | 34.7% |
| H₂S scrubber | 256 | 7,580 | 7,853 | 1.04× | 27.8% |

None of these four reaches the gate. The throughput results isolate B3 relative to the current HEAD, but the legacy ratios inherit the recorded legacy measurements and are target comparisons rather than paired runs.

## Decision

Use B3 as the canonical RK stage path. It removes work that is redundant with endpoint checks while retaining stage domain rejection and `ValidityRequirement` diagnostics. This matches Andy's selected tradeoff. There is no fallback or parallel old implementation. Initial, projection, endpoint, and event-surface paths continue to use full checks.

## Consequences and remaining work

B3's production throughput must be compared with the recorded legacy rates in `.claude/plans/sdk/m5b-baseline.md`; the 3× target remains benchmark-specific. STEP17 shows the next opportunities are the outer dewatering environment/reset layer and model work after integration, especially drinking-water report/sensor work. H2S is far below its legacy throughput and needs separate model/RHS profiling. No accuracy or event semantics change is authorized by this ADR.

## Evidence

Validated measurements and reproduction details are in `.claude/plans/sdk/m5b-step16-results.md` through `m5b-step21-results.md`. The STEP21 runner and artifacts are under `/tmp/claude-1000/codex-m5b/step21/`.
