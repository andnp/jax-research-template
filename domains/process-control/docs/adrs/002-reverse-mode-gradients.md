# ADR 002: Reverse-mode gradients through the guarded integrator

## Status

Accepted

## Context

`process_control.integration.advance` runs nominal substeps in a statically bounded
`lax.fori_loop`. Each nominal substep handles guarded retries in a pending-driven
`lax.while_loop` bounded by `AdvanceBudget.attempts`. Event location, transitions,
and event counts also have finite budgets. A rejected RK4 trial is discarded; a
shortened trial starts from the last accepted state. Event handling commits an
accepted segment before changing the integration context. `Flowsheet.advance`
provides node checks, event surfaces, projections, and ledger quadratures.

The dynamic retry `while_loop` supports `jax.jacfwd` but JAX cannot transpose it
for `jax.grad`. The retry guard, event handling, and held-last-good behavior are
part of the numerical contract and must remain intact. A plain bounded scan makes
reverse mode available, but under an outer `vmap` its lane-wise conditionals become
selections and the scan evaluates unused trial slots for every lane.

## Decision

Use the pending-driven `while_loop` as the only primal driver. It records each
accepted segment's mode context and duration, plus whether projection follows.
The replay chains state through the same RK4/ETDRK4 trial and projection
functions as the primal, so state arrays do not need to be copied into the
tape. Rejected trials are not written. A custom JVP replays this bounded tape
with a fixed `lax.scan`. The replay has no retry driver and no second numerical
kernel. It differentiates only accepted segments, so a discarded trial with a
nonfinite derivative cannot poison the reverse gradient.

The tangent scan uses array masks rather than lane-varying control flow, so an
outer `vmap` can transpose `grad(sum(vmap(rollout)))`. Inactive slots use the
last accepted state and zero duration, with the current context carried through
the inactive tape suffix after the last accepted segment. Discrete retry, event,
mode, and status choices remain fixed; recorded event modes select the stage
context after each transition. A zero nominal duration uses a unit duration
fraction, preserving the instantaneous RHS derivative without evaluating a
zero-over-zero ratio. The primal values and public `AdvanceResult` remain
unchanged.

The custom JVP lifts traced closure values explicitly with
`jax.closure_convert`. Its primal returns the while result and tape; its tangent
replays the tape. The tape is bounded by the nominal substeps and integration
budgets, and is transient to one `advance` call.

The replayed state and quadratures are checked against the while result with
`jnp.allclose(rtol=1e-12, atol=0)`. ETDRK4 can differ by a few ulps when the
same trial is compiled inside the retry loop and the replay scan, so its
recomputed values are the linearization point within this relative tolerance.
Retry counts, accepted-segment counts, event transitions, and status remain
exact (`jnp.array_equal`). This tolerance applies only to the internal replay:
the public primal is still the while result and must remain bit-for-bit equal
to the `d1b2bee7` baseline traces.

Differentiate the selected numerical path. Retry acceptance, halving choice,
crossing and event identity, accepted duration fractions, mode transitions,
status, and held-state selection are held fixed by AD. The derivative follows
accepted RK4/ETDRK4 segments and does not include event-time sensitivity to
state, action, or parameter changes, nor a saltation correction at a mode
discontinuity. It can be discontinuous when a perturbation changes the selected
path. On a held failure, the derivative flows through the previous state, not
the failed proposal. Clipping and projection retain their existing piecewise
derivatives.

`BoundModel` checks each declared exogenous signal and stream field for finite
values within its spec bounds before advancing. Finite out-of-range values are
clipped for the safe evaluation; non-finite values use the field low bound.
During `step`, invalid exogenous input is stop-gradient through that safe
value, sets `StepStatus.exogenous_valid` false, and holds the previous handle
and sensor outputs. This keeps invalid external values from entering the plant
or its reverse pass.

Reverse-mode gradients through raw `advance` or `advance_ode` are undefined
when the initial state is invalid and the guarded system supplies no finite
witness state. Replay can evaluate a non-finite RHS at that origin and produce
NaN gradients; callers must provide a valid initial state or a node-declared
witness before differentiating.

## Implemented replay measurements

Measurements used JAX/JAXlib 0.11.1 on Linux x86_64 CPU with float64 and a
jitted 100-interval rollout. Equalization differentiated its pump ramp rate
and summed level readings. BSM1, BSM1-AvN, and H2S differentiated a scalar
multiplier on the fixed action and summed rewards. BSM1 and BSM1-AvN used one
one-minute interval per benchmark step; AvN used the deterministic seeded
initial state. Compile time is separate from the median of three synchronized
steady runs after warmup. Peak RSS is the process high-water mark after that
single differentiated workload, including Python and JAX runtime memory.

Each advance records at most `substeps * (attempts + events + 1)` tape slots.
With `DEFAULT_BUDGET` (16 attempts and 4 events), capacities are 21 slots per
nominal substep.

| Workload | Slots per advance | `grad` compile / steady | `grad` peak RSS | `jacfwd` compile / steady | `jacfwd` peak RSS |
|---|---:|---:|---:|---:|---:|
| Bound equalization (4 substeps) | 84 | 9.13 s / 22.2 ms | 842,056 KiB | 4.38 s / 9.64 ms | 843,136 KiB |
| BSM1 (4 substeps) | 84 | 22.09 s / 983.0 ms | 1,517,608 KiB | 7.22 s / 884.1 ms | 957,432 KiB |
| BSM1-AvN (6 substeps) | 126 | 89.06 s / 4.180 s | 4,217,948 KiB | 30.22 s / 1.792 s | 1,651,344 KiB |
| H2S sump (10 substeps) | 210 | 15.15 s / 221.6 ms | 1,471,444 KiB | 9.73 s / 173.2 ms | 1,295,040 KiB |

For the main batched RL use, the 64-lane equalization rollout differentiated
per-lane ramp rates over 100 intervals. It compiled in 7.78 s, ran in 251.9 ms
steady state, and reached 1,224,540 KiB peak RSS. The per-lane tape capacity is
84 slots per advance.

An archive-versus-implementation forward run used the same scratch workloads
at 100 intervals. Output leaves were bit-for-bit equal: 67 for equalization,
410 for BSM1, and 235 for H2S. These separate-process timing samples are
measurements, not latency guarantees.

| Workload | d1b2bee7 compile / steady | Accepted-path compile / steady |
|---|---:|---:|
| Bound equalization, vmap 64 | 12.71 s / 3.126 s | 7.63 s / 2.686 s |
| BSM1 | 14.93 s / 347.0 ms | 15.14 s / 292.3 ms |
| H2S | 12.25 s / 35.21 ms | 9.47 s / 33.53 ms |

### Rejected masked-scan prototype measurements

The following reverse-mode table is from the earlier masked-scan prototype,
not the accepted-path replay implementation. It remains here only as rejected
alternative evidence.

| Workload | `grad` compile / steady | `jacfwd` compile / steady | Peak RSS after `grad` / `jacfwd` |
|---|---:|---:|---:|
| Bound equalization; summed level | 18.27 s / 72.7 ms | 14.88 s / 8.3 ms | 1,292,660 / 1,153,168 KiB |
| BSM1; summed effluent flow | 62.52 s / 490.8 ms | 28.97 s / 841.3 ms | 1,606,052 / 1,340,972 KiB |
| H2S; summed pH observation | 66.85 s / 868.1 ms | 48.98 s / 303.6 ms | 2,594,120 / 1,879,564 KiB |

A plain masked-scan primal was also measured before adding the custom-JVP
boundary. Under outer `vmap`, lane-varying conditionals become selections, so
every lane computes trial work for unused fixed scan slots.

| Batch workload, 64 lanes × 100 intervals | Current while compile / steady | Plain masked scan compile / steady | Steady change |
|---|---:|---:|---:|
| Bound equalization | 7.69 s / 245 ms | 9.98 s / 2.821 s | 11.5× slower |
| H2S sump with M1b retry lane | 17.44 s / 9.905 s | 75.77 s / 67.527 s | 6.8× slower |

This rejects using a masked scan as the ordinary primal. The accepted-path
implementation keeps the while result as primal and scans only the recorded
accepted path for tangents.

### Replay control-flow audit

ETDRK4 replay calls `_trial` without nominal coefficients, so it always
recomputes coefficients for the recorded step and bypasses `_trial`'s dynamic
`lax.cond(h == coefficient_step, ...)`. The while primal retains that `cond`
unchanged. The remaining replay call graph (`rk4_trial` or `etdrk4_trial`, stage
checks, `_commit`, `system.project`, and `observe_projection`) contains no
`lax.cond`, `lax.switch`, or `lax.while_loop`; value selection there uses
array-wise `jnp.where` and static Python structure.

The integrator's retry `while_loop`, attempt `switch` and `cond`, and event
location and transition `cond` calls run only while recording the tape. The
event registry's `switch` is likewise outside replay. The scenario and
disturbance `switch` calls resolve inputs before `Flowsheet.advance` and are
not reached from replay.

### Replay numerical and discrete checks

Replay states and quadratures use `jnp.allclose(rtol=1e-12, atol=0)` because
separately compiled ETDRK4 recomputation can differ by a few ulps. Tests assert
retries, accepted-segment counts, event transitions and index, and status
exactly against the while primal. Measured maximum relative state differences
were:

| Case | Maximum relative difference |
|---|---:|
| BSM1 | 0 |
| BSM1-AvN | 8.49591481e-16 |
| M1b retry state | 0 |
| Equalization capacity | 0 |
| Equalization minimum | 0 |

The public primal still comes from the while driver. Its outputs were
bit-for-bit equal to the `d1b2bee7` archive in equalization, BSM1, and H2S
rollouts. The prior plain masked-scan prototype changed BSM1 effluent flow by
at most 4.55e-13 absolute (9.61e-16 relative) and changed one BSM1-AvN info
value by one ULP; those are rejected-prototype results, not implementation
results.

## Alternatives

- **Plain masked-scan primal:** rejected. It enables reverse mode but costs 11.5×
  steady time for batched equalization and 6.8× for batched H2S with one retrying
  lane. Outer `vmap` hides the lane axis from the integrator, so a batch-wide
  conditional cannot skip the trial work.
- **Custom VJP with a separate discrete adjoint:** rejected. The accepted-path
  JVP reuses the existing RK4/ETDRK4 and projection functions, preserves
  `jacfwd`, and lets JAX transpose one fixed replay scan without maintaining a
  second derivative implementation.
- **Static trip-count loop for all primal calls:** rejected because it incurs
  the measured batched scan penalty even when no derivative is requested.
- **Differentiate retry and event decisions:** rejected because these are
  discrete comparisons. The specified result is the local pathwise derivative.

## Consequences

Forward calls, including batched calls, use one while-loop driver and carry a
bounded tape of accepted segments. Gradient calls replay the tape through the
same trial and projection functions. The additional tape can increase compile
time, forward memory, and loop-carry traffic; these costs are measured in the
implementation report. The scan has fixed work slots, but rejected RK trials
are absent from its numerical replay.

`jax.grad` and `jax.jacfwd` both work on the measured equalization, BSM1, and
H2S rollouts. Reverse mode uses more time than the primal and has meaningful
peak-memory costs, particularly on H2S. Gradients remain local to fixed retry,
event, mode, and status decisions; they do not make those boundaries smooth.
`jax.grad(jax.grad(loss))` is unsupported because the custom JVP primal contains
a dynamic `while_loop`; forward-over-reverse `jax.hessian` remains supported.
