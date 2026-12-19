# ADR 004: Historian loading and bound-model replay

## Status

Accepted

## Context

Capability 3 of `SPEC.md` makes polars DataFrames the SDK's only historical-data
input. The SDK turns declared tags into model exogenous inputs and recorded
sensor values, with explicit gaps, shutdowns, and operating modes. Connectors,
plant-specific derivations, scoring, and private historian files remain in
project code. The `historian` dependency is optional; importing
`process_control` must not import polars.

`process_control.model` already declares the boundary needed by a loader:
`Interface` names actions, exogenous values, and sensors; `ExogenousSpec`
distinguishes signal arrays from field-wise `Stream` inputs; each
`FieldSpec`/`SensorSpec` supplies shape, unit, and elementwise limits. A bound
model consumes named mappings and returns finite sensors plus `StepStatus`.
`process_control.sysid.resampling` already canonicalizes irregular
`SignalSeries` through `resample_signal` into `UniformTrace`, whose time-major
JAX arrays retain signal roles, validity, source counts, and segment IDs.
`comparison_arrays`, `comparison_metrics`, and `calibration_residuals` consume
that trace; their small tests exercise the resampler and trace. The project
`h2s_chemistry_fit.py` consumed `sysid.calibration.CalibrationParameter`, not a
second trace or resampler. `sysid.replay` and `sysid.runner.run_replay` are a
separate legacy benchmark-environment adapter contract. They currently have
focused core tests but no project caller of their own. M4 needs named
exogenous, recorded sensor, mask, and bound-model replay access on the same
`UniformTrace` for M6 identification and M7 state estimation.

The call-site inventory therefore keeps `canonicalize`, `resample_signal`,
and `UniformTrace` as the single resampling/trace path. The existing
comparison, calibration-residual, and trace tests continue to exercise that
path; the historian adapter adds tests at its Polars boundary. The bound-model
replay is added beside the existing runner but consumes `UniformTrace`. The
only reason to retain `run_replay` is as an adapter for the eleven
unmigrated benchmark environments; it has no separate historian use. The
M4/M5 roadmap records that boundary and removes it after the last such
environment migrates in M5. `h2s_chemistry_fit.py` is unchanged because it
uses calibration parameter declarations, not resampling or trace APIs.

The project's `h2s_historian.load_historian` reads parquet with pandas,
resamples every numeric column to five minutes with mean, forward-fills then
back-fills, and marks `logged` where both `aic3730_pv` and `aic3731_pv` were
present before filling. `scored_rows` combines that mask with a running fan
(`m3739_pv > 0.5`) and the absence of loop shutdown modes `(4, 2, 0)` in
`aic3730_mode`, `aic3731_mode`, and `fic3734_mode`. `replay_inputs` performs
plant-specific gas, pump, makeup-water, loop, and calendar derivations; those
derivations remain project code. The `analysis/015_*.py` scripts and
`h2s_batch.py`, `h2s_replay.py`, `h2s_scorecard.py`, and
`h2s_block_evidence.py` consume this loader or its masks. The scrubber is not
bound to `BoundModel` until M5, so M4's 015 gate is a load-array comparison,
not plant replay.

## Decision

Add `process_control.historian` as the optional-Polars DataFrame adapter over
`process_control.sysid.resampling`. It converts mapped columns to
`SignalSeries`, calls the existing `resample_signal`/`canonicalize` path, and
extends `UniformTrace` and its schema only for the named binding and masks
needed by a bound model. `UniformTrace` remains the one trace type; no second
historian resampler, trace pytree, or parallel gap-filling path is added.
Bound-model replay is added to `sysid.runner` and consumes that same trace.
The core package performs no file, SQL, or parquet access. A project connector
reads its source and passes the DataFrame in. Project code may use the trace's
named channels for plant-specific derivations, but does not resample or fill a
second copy of the historian.

The existing `sysid.replay`/`run_replay` path remains only as the adapter for
benchmark environments not yet migrated to `BoundModel`. M5 migrates the
remaining benchmark environments and removes that legacy replay contract and
its runner/tests. The M4 roadmap edit records this transitional boundary and
its M5 removal condition. `UniformTrace` remains canonical throughout.

### Tag mapping and validation

Each `TagBinding` declares a DataFrame column, its asserted source unit, an
affine conversion (`scale`, `offset`), a target path, and a per-tag aggregation
rule (`mean` or `bucket_last`). A target is one of:

- `exogenous.<spec>` for a signal-valued `ExogenousSpec`;
- `exogenous.<spec>.<field>` for one field of a stream-valued spec, with an
  optional component index for vector fields;
- `sensor.<name>` for a recorded sensor; or
- `action.<name>` for a recorded action.

A source tag is resampled once and can also remain available under its source
name in the trace's `channels` mapping. This preserves inputs needed by
project-owned derivations without moving those derivations into the SDK. A
stream is assembled from its mapped `flow`, `components`, `temperature_k`, and
`pressure_pa` fields in the declared component order. Every scalar element of
a required target shape must be supplied exactly once; partial vectors,
duplicate writers, unresolved target paths, or missing required DataFrame
columns fail validation.

`HistorianMap` is validated against `Interface` before values are loaded. The
target unit must exactly match the spec unit, target shapes and component
indices must fit the declared shape, and each affine conversion must be finite.
Polars columns do not carry a trustworthy physical-unit contract, so
`source_unit` is an explicit mapping assertion; the loader does not infer or
guess conversions. The map records both source and target units and the
conversion. After resampling and conversion, finite observed values are
compared with the target's elementwise low/high limits. Samples are preserved;
an `in_bounds` mask is added per target, with violation counts available from
that mask. Bound violations are data, not load errors: analyzer clips, spikes,
and calibration excursions must remain inspectable. During replay, unchanged
exogenous values reach `BoundModel.step`, which reports invalid exogenous
values and holds the step under its existing contract. Missing columns,
unresolved targets, wrong declared units, shape mismatches, duplicate or
incomplete target elements, and a tag with no observation at all raise an
actionable `HistorianValidationError` (a `ValueError`) naming the correction.
Non-finite samples are gaps, not bound violations.

### Time axis and resampling

`HistorianMap` names the timestamp column and a positive fixed sample period.
Timezone-aware timestamps are converted to UTC. Naive timestamps require an
explicit IANA source timezone; ambiguous or nonexistent local times are a load
error, and unknown zones fail map validation. The sample period must be an
exact integer number of nanoseconds. The grid is anchored to UTC epoch
multiples of the sample period. The loader computes each source bin from UTC
`int64` nanoseconds and integer floor division; the trace's `time_ns` is
authoritative and its floating `time` view is informational. A timestamp
belongs to the half-open interval `[grid_time, grid_time + period)`; the output
time is the interval's left edge, including the bin containing the first
timestamp.

Aggregation is declared per tag: `mean` is the arithmetic mean of finite raw
samples in that interval, and `bucket_last` is the latest non-missing sample
by timestamp with stable source-row order breaking ties. These aggregations
share one integer-bin segment reduction; the historian computes the ordering
and bins once and aggregates its value columns together. Null and non-finite
numeric values are missing. Empty bins remain gaps. There is no
implicit interpolation or inferred aggregation. For the 015 compatibility
map, every current numeric column, including the three mode columns, uses
`mean`, matching the existing pandas resample. Switching mode aggregation to
`bucket_last` is a separate project numeric-change follow-up, not part of M4.

### Gaps and scoring masks

Before filling, the loader records one `observed` boolean vector per tag; callers
derive its gap mask by negation. Values are filled forward and then backward
only to provide finite replay inputs, matching the existing project policy.
A mapped tag with no observed value anywhere is an error. The fill never
changes its observation mask. Derived row masks use only threshold
comparisons, set membership, and `and`/`or`/`not` over named channels; this is
the complete predicate language. They do not run arbitrary callbacks in JAX.
Channel predicates are false on unobserved rows and where the raw channel is
non-finite; filled values never satisfy them. This finite check happens before
mode rounding. Empty `in` sets evaluate false, while empty `not_in` sets
evaluate true only on observed finite rows.
Callers retain one `observed` mask per tag and named predicates in the trace. A scoring
mask must explicitly combine required-tag observation masks with its
operating predicates, so filled values are never scored as measurements.

Raw `channels` retain the resampled numeric values and dtype, including the
float mode columns needed for the 015 array comparison. In addition, declared
mode channels are rounded with the existing nearest-integer convention and
exposed in a separate `modes` mapping as `int32` arrays. The trace retains
each mode's observation mask. The 015 map defines `logged` as both
analyzer tags observed, `fan_running` as `m3739_pv > 0.5`,
`loop_shutdown` as any of the three loop modes in `(4, 2, 0)`, and
`scored = logged & fan_running & ~loop_shutdown`. These component masks and
the combined score mask remain separate. Gaps in modes are filled for replay
but excluded by observation masks where a score requires those modes.
Membership predicates on a declared mode use the rounded integer `modes`
array, not the raw floating-point channel mean; non-finite mode values map to
zero in that convenience view and remain distinguishable through their
observation masks. `TraceSchema.signals` is the single ordered view of signal
metadata with global and role-local column offsets.

### Loaded trace and windows

`UniformTrace` remains the registered JAX pytree of time-major arrays, with
static `TraceSchema` and historian binding metadata. Its named view exposes
UTC `time_ns`, resampled `channels`, `exogenous` values keyed by spec name
(stream values are mappings of their four fields), recorded `sensors`,
optional recorded `actions`, per-tag `observed` and `in_bounds` masks,
integer `modes`, and named derived masks. Raw `channels` retain floating-point
mode values needed by the 015 comparison; the separate `modes` view contains
the rounded `int32` codes. Exogenous and sensor arrays have shape
`(steps, *declared_shape)`; stream fields follow their field shapes. The trace
retains source tags needed by project derivations. M6/M7 select start/stop
slices from the existing `UniformTrace` arrays at use sites; they do not
build another host DataFrame or eagerly copy a window.

### Bound-model replay

`sysid.runner.replay_bound_model(model, params, trace, key, actions=None)`
initializes the model using the first exogenous row, then scans one
`BoundModel.step` for each trace row, including row zero as the first interval
input. It uses the trace's recorded action arrays when `actions` is omitted;
otherwise the caller supplies time-major action arrays keyed by action spec.
Exactly one row produces one control-period step. Per-interval keys are
derived deterministically from `key` and the row index. This path shares
`UniformTrace`; `run_replay` remains only for the legacy benchmark-environment
boundary and is removed with that boundary in M5.

The replay result contains predicted named sensors, stacked `StepStatus`
fields, aligned recorded sensors and masks, input actions/exogenous rows, and
the final handle. `predicted_sensors[i]` is an end-of-interval reading sampled
at `t_i + period`, whereas `recorded_sensors[i]` summarizes the bucket
`[t_i, t_i + period)`; replay does not shift either array. A held or failed step is not converted into an exception
or hidden truncation: `BoundModel.step` returns its previous handle and finite
sensors with the held status, and the scan continues over later rows. Gaps
receive no replay-specific treatment; finite filled inputs are passed through
the model and their original masks travel unchanged with the result. Scoring
uses those masks downstream.

Rule 1 alignment uses one JAX-traceable operation for both eager fidelity checks
and vectorized candidate scoring. Point readings at row `i` compare with the
prediction at the end of interval `i - 1`. Bucket means compare with the
composite trapezoid over the model's nominal substep sensor readings; row zero
uses the replay's initial sensor reading, or is masked when no initial reading
is available. The comparison pairs and fidelity report retain the sampling
kind and averaging method as provenance. This composite rule is exact for
linear within-interval signals and resolves clipping kinks when a substep
boundary captures the change in slope.

### Optional dependency boundary

Polars stays in the existing optional `historian` extra. Only
`process_control.historian` imports it; `process_control`, `process_control.sysid`,
its model, and benchmark packages remain importable without that extra. A subprocess
import-boundary test blocks imports of `polars`, verifies `import
process_control` succeeds without loading it, and verifies historian use gives
the ordinary missing-extra import error. Historian-specific tests run with
the extra; non-historian package tests do not require it.

### 015 acceptance and project migration

Before deleting the pandas resample/fill implementation, a project test runs
the old loader and the SDK loader in the same process on the local 015 file.
It compares the UTC index and each of these 38 numeric columns in source order:

`aic3730_sprl`, `aic3731_sprl`, `fic3734_sprl`, `pdic3738_sprl`,
`rlcore_opcua_wd`, `fi_0871`, `aic3730_mode`, `aic3730_sp`, `aic3730_pv`,
`aic3730_out`, `aic3731_mode`, `aic3731_sp`, `aic3731_pv`, `aic3731_out`,
`pdic3738_mode`, `pdic3738_sp`, `pdic3738_pv`, `pdic3738_out`, `pi0169`,
`li3734`, `fi0872`, `ai0879a`, `ai0879b`, `ai0879c`, `arc0879c_out`,
`ti0880`, `ai0897b`, `fic3734_mode`, `fic3734_sp`, `fic3734_pv`,
`fic3734_out`, `fv3735_pv`, `m3739_pv`, `m3730a_pv`, `m3730b_pv`,
`m3731a_pv`, `m3731b_pv`, and `watchdog`.

The SDK loader and `sysid.resampling` never mutate JAX global configuration.
`UniformTrace` dtype follows the caller's `jax_enable_x64` setting, and SDK
round-trip tests cover both float32 and float64 callers. The 015 project
adapter runs its DataFrame conversion in a local `jax.enable_x64(True)` context
to preserve float64 values; `h2s_chemistry_fit.steady_dosing` already uses a
local context for its chemistry solve. The current benchmark registry only
contains equalization (`requires_x64=False`), so it does not provide an H₂S
precision context for the 015 loader. Float arrays use `rtol=1e-12, atol=1e-12`:
both paths aggregate float64
samples, and this allows only reduction-order roundoff while detecting a
changed bin, fill, or source value. Column names/order, timestamps, the
pre-fill `logged` mask, and `scored_rows` are exact comparisons. The reference
is generated from the old code during this same-process migration check; no
customer values or value-bearing fixture are committed. The project check
runs when the 015 file is present and skips otherwise. Plant-specific
`replay_inputs`, `censored_h2s`, fan-law scaling, conductivity scaling, loop
and pump derivations remain in project code.

The project migration changes only `process_control_baselines/h2s_historian.py`
and `tests/small/test_h2s_historian.py`: the parquet read remains project
code, its adapter sends a Polars DataFrame through the SDK loader, then builds
the same pandas frame with the same columns, UTC index, and `logged` column
from `UniformTrace.channels` and observation masks. `scored_rows` evaluates
the shared SDK predicates on the edited frame's existing columns and `logged`
mask, without resampling or gap filling, then returns a pandas Series.
`replay_inputs` and other
plant-specific derivations remain in the same project module. The callers in
`analysis/015_domain_randomization.py`, `analysis/015_joint_search.py`,
`analysis/015_ph_buffering.py`, `analysis/015_scorecard.py`,
`process_control_baselines/h2s_batch.py`, `h2s_replay.py`, `h2s_scorecard.py`,
and `h2s_block_evidence.py` keep their current DataFrame contract and need no
changes. `h2s_chemistry_fit.py` uses `sysid.calibration` only and is also
unchanged. (Amended 2026-12-18: core `1fac9137` removes `sysid.calibration`; the
project record moves to `sysid.parameter_space` in a follow-up project change.) Pandas remains a project dependency for this preserved API and its
analysis/reporting DataFrame/Series operations; pandas resampling and fill
are removed from the historian path. Polars is declared by the core
`historian` extra and used by the project connector to build the input
DataFrame.

## Consequences

Historical values enter the SDK through one typed polars-to-JAX loader, while
source access and plant-specific interpretation stay with the project. The
trace gives replay, system identification, and state estimation one aligned
data contract, and explicit masks prevent imputed values from becoming
evidence. Polars users opt into the `historian` extra; non-historian users do
not acquire a runtime dependency. M4 does not bind or replay the H₂S plant;
that migration remains M5.
